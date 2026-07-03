
import math
import copy
import os.path
import random
import einops
import itertools
import matplotlib.pyplot as plt
import json
import pickle
import tqdm
import numpy as np
import torch
import torch.nn as nn
import torchvision
import torch.distributed as dist
from types import MethodType
from torch.nn import functional as F
from textblob import TextBlob
from peft import LoraConfig, get_peft_model

from lavis.models.base_model import concat_all_gather
from lavis.common.registry import registry
from lavis.models.blip2_models.blip2_t5 import Blip2T5
from dynrefer.models.tagging_heads.bert import BertConfig, BertModel
from dynrefer.models.tagging_heads.asymmetric_loss import AsymmetricLoss
from torchvision.models.vision_transformer import MLPBlock
from functools import partial

import logging
from DCNv4.functions import DCNv4Function
from torch.nn.init import xavier_uniform_, constant_



# logging.basicConfig(
#     filename="/media/yanxiuying/DynRefer/output/samples_log1.log",  # 日志文件名
#     level=logging.INFO,          # 日志级别
#     format="%(asctime)s - %(message)s",  # 日志格式
# )


# 类 CustomDCNv4 是一种自定义的动态卷积网络（Deformable Convolution Network, DCN）实现，
# 用于在卷积过程中灵活调整卷积核的偏移量。
# 此网络在传统卷积的基础上引入了动态特征提取，增强了对图像内容的适应性和描述能力，
# 尤其适合用于包含复杂特征的任务（如目标检测或分割）。
class CustomDCNv4(nn.Module):
    def __init__(
            self,
            channels=64,  # 通道数
            kernel_size=3,# 卷积核尺寸
            stride=1,     # 步长
            pad=1,        # 填充
            dilation=1,   # 膨胀率
            group=4,      # 分组数，分组卷积减少计算量
            offset_scale=1.0, # 偏移量缩放
            dw_kernel_size=3, # 深度可分离卷积核尺寸
            center_feature_scale=False, # 是否启用中心特征缩放模块
            remove_center=False, # 是否移除中心
            output_bias=True, # 输出是否带偏置
            without_pointwise=False, # 是否禁用逐点卷积
            **kwargs):
        """
        DCNv4 Module
        :param channels
        :param kernel_size
        :param stride
        :param pad
        :param dilation
        :param group
        :param offset_scale
        :param act_layer
        :param norm_layer
        """
        super().__init__()
        if channels % group != 0:
            raise ValueError(
                f'channels must be divisible by group, but got {channels} and {group}')
        _d_per_group = channels // group

        # you'd better set _d_per_group to a power of 2 which is more efficient in our CUDA implementation
        assert _d_per_group % 16 == 0

        self.offset_scale = offset_scale
        self.channels = channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation
        self.pad = pad
        self.group = group
        self.group_channels = channels // group
        self.offset_scale = offset_scale
        self.dw_kernel_size = dw_kernel_size
        self.center_feature_scale = center_feature_scale
        self.remove_center = int(remove_center)
        self.without_pointwise = without_pointwise

        # 定义卷积核大小和移除中心位置后的偏移数
        self.K =  group * (kernel_size * kernel_size - self.remove_center)

        # 定义深度可分离卷积（depthwise convolution），用于生成偏移和掩码输入。如果 dw_kernel_size 非空，则该层会被初始化。
        if dw_kernel_size is not None:
            self.offset_mask_dw = nn.Conv2d(channels*2, channels, dw_kernel_size, stride=1, padding=(dw_kernel_size - 1) // 2, groups=channels)
        
        # offset_mask 是一个全连接层，将通道数映射到卷积核偏移的维度空间，以生成偏移量和掩码。
        self.offset_mask = nn.Linear(channels, int(math.ceil((self.K * 3)/8)*8))

        # 如果 without_pointwise 为 False，则使用逐点卷积对每个通道的特征进行变换，包括一个输入和一个输出投影层。
        if not without_pointwise:
            self.value_proj = nn.Linear(channels, channels)
            self.output_proj = nn.Linear(channels, channels, bias=output_bias)
        
        # 初始化偏移掩码和卷积层的权重和偏置。
        self._reset_parameters()

        # 如果启用了中心特征缩放（center_feature_scale），则初始化权重和偏置，
        # 并定义 CenterFeatureScaleModule 作为中心特征缩放模块。
        if center_feature_scale:
            self.center_feature_scale_proj_weight = nn.Parameter(
                torch.zeros((group, channels), dtype=torch.float))
            self.center_feature_scale_proj_bias = nn.Parameter(
                torch.tensor(0.0, dtype=torch.float).view((1,)).repeat(group, ))
            self.center_feature_scale_module = CenterFeatureScaleModule()

    # 该方法初始化偏移掩码和投影层的参数。使用常量初始化偏移掩码，
    # 而对 value_proj 和 output_proj 层则使用 xavier_uniform_ 初始化权重，偏置设置为零。
    def _reset_parameters(self):
        constant_(self.offset_mask.weight.data, 0.)
        constant_(self.offset_mask.bias.data, 0.)
        if not self.without_pointwise:
            xavier_uniform_(self.value_proj.weight.data)
            constant_(self.value_proj.bias.data, 0.)
            xavier_uniform_(self.output_proj.weight.data)
            if self.output_proj.bias is not None:
                constant_(self.output_proj.bias.data, 0.)

    # 前向计算方法 
    def forward(self, ref, input):        
        N, C, H, W = input.shape
        input = input.reshape(N, C, -1).permute(0, 2, 1)
        # 输入 input 的形状调整为 [N, H * W, C]，其中 N 为批次大小，C 为通道数。
        x = input

        # 如果 without_pointwise 为 False，则 value_proj 投影层应用于 x，并将 x 调整为 [N, H, W, -1] 的形状。
        if not self.without_pointwise:
            x = self.value_proj(x)
        x = x.reshape(N, H, W, -1).contiguous()
        
        # 通过 offset_mask_dw 层计算 offset_mask_input，如果存在 dw_kernel_size，则 offset_mask_input 包含偏移量。
        if self.dw_kernel_size is not None:
            offset_mask_input = self.offset_mask_dw(torch.cat([input.view(N, H, W, C).permute(0, 3, 1, 2), ref], dim=1))
            offset_mask_input = offset_mask_input.permute(0, 2, 3, 1).view(N, -1, C)
        else:
            offset_mask_input = input

        # 通过 offset_mask 层生成最终的偏移掩码，并调整为 [N, H, W, -1] 的形状。
        offset_mask = self.offset_mask(offset_mask_input).reshape(N, H, W, -1)

        # 调用自定义的 DCNv4Function，使用偏移掩码、卷积核大小、步幅、填充等参数进行动态卷积计算。
        x_proj = x
        x = DCNv4Function.apply(
            x, offset_mask,
            self.kernel_size, self.kernel_size,
            self.stride, self.stride,
            self.pad, self.pad,
            self.dilation, self.dilation,
            self.group, self.group_channels,
            self.offset_scale,
            256,
            self.remove_center
            )

        # 若启用中心特征缩放，则应用 center_feature_scale_module 进行缩放，并将缩放结果应用到输出 x 上。
        if self.center_feature_scale:
            center_feature_scale = self.center_feature_scale_module(
                x, self.center_feature_scale_proj_weight, self.center_feature_scale_proj_bias)
            center_feature_scale = center_feature_scale[..., None].repeat(
                1, 1, 1, 1, self.channels // self.group).flatten(-2)
            x = x * (1 - center_feature_scale) + x_proj * center_feature_scale

        # 将 x 的形状调整为输出格式 [N, C, H, W]，并通过 output_proj 进行逐点卷积。
        x = x.view(N, -1, C)
        if not self.without_pointwise:
            x = self.output_proj(x)
        x = x.reshape(N, H, W, C).permute(0, 3, 1, 2)
        
        return x



@registry.register_model("dynrefer_t5")
class DynReferT5(Blip2T5):

    # 4.1 修改
    _cached_state_dict = None  # 用于缓存加载的权重

    def __init__(self, *args, **kwargs):
        self.kwargs = kwargs
        base_kwargs = copy.deepcopy(kwargs)
        base_kwargs_keys = ["vit_model", "img_size", "drop_path_rate", "use_grad_checkpoint", "vit_precision",
                            "freeze_vit", "num_query_token", "t5_model", "prompt", "max_txt_len",
                            "apply_lemmatizer"]
        for key in kwargs.keys():
            if key not in base_kwargs_keys:
                base_kwargs.pop(key)
        super().__init__(*args, **base_kwargs)

        
        
        # # 定义soft_prompt
        # self.soft_prompt_length = kwargs.get("soft_prompt_length", 10)  # Soft Prompt 的长度
        # self.t5_embed_dim = self.t5_model.config.d_model  # T5 embedding dim

        # # ...在self.t5_embed_dim定义后...
        # self.global_proj = nn.Linear(self.visual_encoder.embed_dim, self.t5_embed_dim)
        # # 初始化 soft_prompt 向量参数 ===
        # self.soft_prompt = nn.Parameter(
        #         torch.randn(self.soft_prompt_length, self.t5_embed_dim) * 0.02
        #     )
        
        
        # 视觉编码器配置
        num_views = kwargs.get("num_views", 2) # 获取视图数，用于多视图输入 （3）
        print("num_views是：",num_views)
        self.num_views = num_views
        vit_model = kwargs.get("vit_model", "eva_clip_g") # 获取视觉编码器模型名称 （）
        print("vit_model是：",kwargs.get("vit_model"))
        self.vit_model = vit_model

        # contextual visual embedding module
        # 视觉编码器相关模块的设置 获取不同的输入图像尺寸、补丁大小（patch size）和视觉嵌入维度
        if vit_model == "eva_clip_g":
            input_image_size = self.visual_encoder.image_size
            patch_size = self.visual_encoder.patch_embed.patch_size[0]
            vision_embed_dim = self.visual_encoder.embed_dim
        else:
            # vit-large model
            input_image_size = self.visual_encoder.input_resolution
            patch_size = self.visual_encoder.conv1.kernel_size[0]
            vision_embed_dim = self.visual_encoder.num_features
        # 定义一个 RoIAlign 操作，用于对图像特征进行区域对齐
        # 输出大小为 input_image_size // patch_size，空间缩放比例为 1 / patch_size，采样比例为 2
        self._roi_align = torchvision.ops.RoIAlign(output_size=input_image_size // patch_size,
                                                   spatial_scale=1 / patch_size,
                                                   sampling_ratio=2)
        
        # 上下文视觉嵌入模块
        self.cvem_align =  CustomDCNv4(vision_embed_dim) # 使用 CustomDCNv4 定义视觉特征对齐模块
        # 定义了一个多层感知器（MLP），将多视角特征进行融合和映射到视觉嵌入维度。
        self.cvem_mlp = nn.Sequential(
            nn.Linear(vision_embed_dim * num_views, vision_embed_dim),
            nn.ReLU(),
            nn.Linear(vision_embed_dim, vision_embed_dim))
        
        # control embedding module
        # 控制嵌入模块 定义一个控制嵌入参数 cem_memory，用于保存控制信息
        self.cem_memory = nn.Parameter(torch.zeros(self.t5_model.model_dim))

        # clip text encoder
        # Clip文本编码器
        self.build_clip_text_encoder()

        # region tagging
        # 区域标签模块
        self.build_tag_embeds()
        embed_dim = 256
        # 从 JSON 文件加载 Bert 配置
        tag_bert_config = BertConfig.from_json_file(
            kwargs.get("tag_bert_config", "dynrefer/models/model_configs/tag_bert_config.json"))
        tag_bert_config.encoder_width = embed_dim
        tag_bert_config.hidden_size = embed_dim
        tag_bert_config.intermediate_size = embed_dim * 4
        self.tag_head = BertModel(config=tag_bert_config, add_pooling_layer=False) # 使用 BERT 模型初始化标签头（tag head）
        del self.tag_head.embeddings
        for layer in self.tag_head.encoder.layer:
            del layer.attention
        
        # 将视觉和文本特征投影到标签嵌入维度。
        self.tag_vision_proj = nn.Linear(self.Qformer.config.hidden_size, embed_dim)
        self.tag_text_proj = nn.Linear(self.clip_embeds.shape[-1], embed_dim)

        # 全连接层，用于标签预测。
        self.tag_fc = nn.Linear(tag_bert_config.hidden_size, 1)
        self.tag_weight = 0.01

        # 定义标签损失函数。
        self.tag_loss_function = AsymmetricLoss(gamma_neg=7, gamma_pos=0, clip=0.05)

        # attribute
        # 属性模块
        self.build_att_embeds()
        self.attr_weight = 0.5
        self.attr_head = BertModel(config=tag_bert_config, add_pooling_layer=False)
        del self.attr_head.embeddings
        for layer in self.attr_head.encoder.layer:
            del layer.attention
        self.attr_text_proj = nn.Linear(self.att_embeds.shape[-1], embed_dim)
        self.attr_vision_proj = nn.Linear(self.Qformer.config.hidden_size, embed_dim)
        self.attr_fc = nn.Linear(tag_bert_config.hidden_size, 1)
        # 可训练的参数，用于属性权重调整
        self.attr_t = nn.Parameter(math.log(10) * torch.ones([]))
        self.attr_b = nn.Parameter(-10 * torch.ones([]))

        # open-vocabulary
        # 开放词汇嵌入模块
        self.build_ov_embeds()

        # Trainable parameters
        # 可训练参数设置
        names = ["cvem", "cem", "tag", "attr", "Qformer", "t5_proj"]
        self.finetune_llm = kwargs.get("finetune_llm", False)
        if self.finetune_llm:
            lora_config = LoraConfig(
                r=64, lora_alpha=128, lora_dropout=0.0,
                target_modules=["embed_tokens", "lm_head", "q", "v"]
            )

            self.t5_model = get_peft_model(self.t5_model, lora_config)
            self.t5_model.to(torch.float32)
            names.extend(["lora"])
        params = [0] * len(names)

        trainable_params = 0
        all_params = 0
        for param_name, param in self.named_parameters():
            all_params += param.numel()
            param.requires_grad = False
            for idx, name in enumerate(names):
                if name in param_name:
                    param.requires_grad = True
                    trainable_params += param.numel()
                    params[idx] += param.numel()
                    break
        print(f"[trainable ratio : {trainable_params / all_params}]")
        logging.info(f"[trainable ratio : {trainable_params / all_params}]")
        for idx, name in enumerate(names):
            print(f"[{name} ratio : {params[idx] / all_params}]")
            logging.info(f"[{name} ratio : {params[idx] / all_params}]")

    # 初始化并构建 DynReferT5 类的文本编码器
    # 根据视觉模型类型，选择相应的文本编码器（TextTransformer 或 CLIPTextModel）并加载预训练权重，
    # 配置文本分词器（tokenize 或 CLIPTokenizer），并将模型和分词器移动到 GPU 上。
    def build_clip_text_encoder(self):
        if self.vit_model == "eva_clip_g":
            import torch.nn as nn
            from dynrefer.models.eva_clip.clip import tokenize
            from dynrefer.models.eva_clip.eva_model import TextTransformer
            # 实例化 TextTransformer 类并配置其参数
            text_encoder = TextTransformer(
                vocab_size=49408, # 词汇表大小
                width=768, # 编码器宽度（特征嵌入维度）
                layers=12, # 编码器层数
                heads=12, # 多头注意力数
                context_length=77, # 上下文长度（最大输入文本长度）
                embed_dim=1024, # 最终嵌入维度
                act_layer=nn.GELU) # 激活函数
            
            # # 加载模型权重
            # state_dict = torch.load("ckpts/eva_clip_psz14.pt", map_location="cpu") 
            # # 对加载的权重进行筛选和重命名。
            # # 只保留键名包含 "text" 的权重，并去掉前缀以使其符合 TextTransformer 的参数名称。
            # state_dict = {k[5:]: v for k, v in state_dict.items() if "text" in k}

            # 4.1 修改
             # 检查是否已缓存权重
            if DynReferT5._cached_state_dict is None:
                state_dict = torch.load("ckpts/eva_clip_psz14.pt", map_location="cpu")
                # 筛选并重命名权重
                state_dict = {k[5:]: v for k, v in state_dict.items() if "text" in k}
                DynReferT5._cached_state_dict = state_dict  # 缓存权重
            else:
                state_dict = DynReferT5._cached_state_dict


            incompatible_keys = text_encoder.load_state_dict(state_dict, strict=False)
            # 将 text_encoder 移动到 GPU 
            self.text_encoder = text_encoder.to("cuda")
            # 将 tokenize 函数赋值给 self.text_tokenize，用于后续的文本标记处理。
            self.text_tokenize = tokenize
        else:
            from transformers import CLIPTextModel, CLIPTokenizer
            self.text_encoder = CLIPTextModel.from_pretrained("ckpts/clip-vit-large-patch14", torch_dtype=torch.float32).to("cuda")
            self.text_tokenize = CLIPTokenizer.from_pretrained("ckpts/clip-vit-large-patch14", torch_dtype=torch.float32)

    # 加载标签列表，将标签文本编码成嵌入向量（embedding），并将这些嵌入向量保存为模型的参数
    def build_tag_embeds(self):
        # tag_list = self.kwargs.get("tag_list", "dynrefer/models/model_configs/ram_tag_list.txt")
        tag_list = self.kwargs.get("tag_list", "dynrefer/common/tagging/sorted_terms.txt")
        with open(tag_list, "r") as fr:
            self.tag_list = fr.readlines()
        # 遍历标签列表，去除每个标签字符串的首尾空格，以获得干净的标签名称。
        self.tag_list = [tag.strip() for tag in self.tag_list]
        # 列表长度
        self.num_tags = len(self.tag_list)

        # 空列表 存储每个标签的嵌入向量
        clip_embeds = []
        # 每次处理bs个标签
        bs = 64
        # 将标签列表分批处理
        bs_tag_list = [self.tag_list[i:i+bs] for i in range(0, len(self.tag_list), bs)]
        # 遍历批量标签，获取嵌入
        for tags in tqdm.tqdm(bs_tag_list):
            clip_embed = self.encode_text(tags)
            clip_embeds.append(clip_embed.detach().cpu())
        # 将 clip_embeds 列表中的所有嵌入向量沿第 0 维拼接成一个大的张量。
        clip_embeds = torch.cat(clip_embeds, 0)
        # 将嵌入向量转换为模型的可训练参数
        self.clip_embeds = torch.nn.Parameter(clip_embeds)

    # 用于构建模型的属性嵌入（attribute embeddings），
    # 通过从配置文件中加载属性数据，生成属性模板，并将这些模板编码成嵌入向量，
    # 最后将这些嵌入向量保存为模型的可训练参数
    def build_att_embeds(self):
        # ovad_file = self.kwargs.get("ovad_file", "dynrefer/models/model_configs/ovad2000.json")
        ovad = json.load(open(ovad_file, "r"))
        object_word = "object" if False else ""  # 用于指示模板中的目标词（在这里默认不使用 "object"）
        use_prompts = ["the"]   # 定义了用于生成模板的词语（在这里使用 "the"）
        from dynrefer.common.evaluation.ovad.misc import object_attribute_templates, ovad_validate

        # unconditional embeddings
        all_att_templates = []  # 存储所有生成的属性模板
        all_att_syns = []  # 存储属性的所有同义词

        # 生成属性模板
        for att_dict in ovad["attributes"]:
            att_w_type = att_dict["name"]
            att_type, att_list = att_w_type.split(":")
            is_has = att_dict["is_has_att"]
            dobj_name = (
                att_type.replace(" tone", "")
                # So far only for tone worked to remove the word
                # .replace(" color", "")
                # .replace(" pattern", "")
                # .replace(" expression", "")
                # .replace(" type", "")
                # .replace(" length", "")
            )

            # extend the maturity to include other words
            # 扩展特定属性的同义词
            if att_list == "young/baby":
                att_list += "/kid/kids/child/toddler/boy/girl"
            elif att_list == "adult/old/aged":
                att_list += "/teen/elder"
            
            # 根据模板生成属性表达形式
            att_templates = []
            for syn in att_list.split("/"):
                for prompt in use_prompts:
                    for template in object_attribute_templates[is_has][prompt]:
                        if is_has == "has":
                            att_templates.append(
                                template.format(
                                    attr=syn, dobj=dobj_name, noun=object_word
                                ).strip()
                            )
                        elif is_has == "is":
                            att_templates.append(
                                template.format(attr=syn, noun=object_word).strip()
                            )
                        all_att_syns.append(syn)

            all_att_templates.append(att_templates)

        # 统计同义词数量并展平模板列表
        len_synonyms = [len(att_synonyms) for att_synonyms in all_att_templates]
        all_att_templates = list(itertools.chain.from_iterable(all_att_templates))

        # 批量编码属性模板为嵌入向量
        att_embeds = []
        bs = 64
        att_list = [all_att_templates[i:i + bs] for i in range(0, len(all_att_templates), bs)]
        for att in tqdm.tqdm(att_list):
            att_embed = self.encode_text(att)
            att_embeds.append(att_embed.detach().cpu())

        att_embeds = torch.cat(att_embeds, 0)

        self.att_embeds = torch.nn.Parameter(att_embeds)

        # 建立同义词到模板的映射
        self.syn2template = dict()
        for syn, template in zip(all_att_syns, all_att_templates):
            if syn not in self.syn2template:
                self.syn2template[syn] = [template]
            else:
                self.syn2template[syn].append(template)
        # 保存每个属性的同义词数量
        self.att_len_synonyms = len_synonyms

    # 用于构建开放词汇（open vocabulary）的嵌入向量
    def build_ov_embeds(self):
        # ov_file = self.kwargs.get("ov_file", "dynrefer/models/model_configs/coco.json")
        ov_classes = json.load(open(ov_file, "r"))
        # 定义提示词并格式化类别名称
        prompt = "the {}"
        self.ov_classes = ov_classes
        ov_classes = [prompt.format(class_text.lower()) for class_text in ov_classes]
        # 对每批类别字符串进行编码并存储嵌入
        ov_embeds = []
        bs = 64
        ov_list = [ov_classes[i:i + bs] for i in range(0, len(ov_classes), bs)]
        for vocab in tqdm.tqdm(ov_list):
            ov_embed = self.encode_text(vocab)
            ov_embeds.append(ov_embed.detach().cpu())
        ov_embeds = torch.cat(ov_embeds, 0)
        self.ov_embeds = torch.nn.Parameter(ov_embeds)

    # 将输入文本编码为嵌入向量
    def encode_text(self, texts):
        if self.vit_model == "eva_clip_g":
            # 调用 self.text_tokenize 对 texts 进行标记化（tokenization），转换成可供模型处理的张量格式，并将其移至 GPU 上
            clip_embed = self.text_tokenize(texts).to("cuda")
            # 将标记化后的文本输入 self.text_encoder（一个 eva_clip 模型的文本编码器），生成文本的嵌入向量 clip_embed
            clip_embed = self.text_encoder(clip_embed)
        else:
            text_input = self.text_tokenize(texts,
                                            padding="max_length",
                                            max_length=self.text_tokenize.model_max_length,
                                            truncation=True,
                                            return_tensors="pt")
            clip_embed = self.text_encoder(text_input.input_ids.to("cuda")).pooler_output
        return clip_embed

    
    # 根据给定的区域边界框（region_bboxes）从输入的图像嵌入张量中提取感兴趣区域（ROI）的特征
    def roi_align(self, embeds, region_bboxes):
        # prepare cls image embeds and spatio image embeddings
        # 准备分类图像嵌入和空间图像嵌入
        # 将嵌入张量的第一个元素（通常是分类嵌入）提取到 cls_image_embeds 中，
        # 其余元素（空间图像嵌入）提取到 spatio_image_embeds 中。
        spatio_image_embeds = embeds[:, 1:]
        cls_image_embeds = embeds[:, 0][:, None]
        b, hw, c = spatio_image_embeds.shape 
        ns = int(b/self.num_views)
        h, w = int(math.sqrt(hw)), int(math.sqrt(hw))
        spatio_image_embeds = spatio_image_embeds.reshape(b, h, w, c).permute(0, 3, 1, 2)  # [batch_size, channels, height, width]

        # extract roi features
        bboxes = region_bboxes
        ids = torch.arange(len(bboxes)).to(bboxes).to(torch.int64)
        rois = torch.cat([ids[:, None], bboxes], -1)
        # 从 spatio_image_embeds 中提取出 rois 指定的区域嵌入，存入 spatio_rois_embeds 中
        spatio_rois_embeds = self._roi_align(spatio_image_embeds, rois)

        # alignment
        spatio_rois_embeds = einops.rearrange(spatio_rois_embeds, "(s v) c h w -> v s c h w", v=self.num_views, s=ns)
        # target：提取除第一个视角之外的所有视角嵌入。
        target = spatio_rois_embeds[1:].reshape(-1, c, h, w)
        # source：将第一个视角嵌入复制多次，与 target 对齐
        source = spatio_rois_embeds[0:1].repeat(self.num_views -1, 1, 1, 1, 1).reshape(-1, c, h, w)
        target = self.cvem_align(source, target)
        # 将第一个视角嵌入和对齐后的其他视角嵌入连接。
        spatio_rois_embeds = torch.cat([spatio_rois_embeds[0], target], dim=0)
        spatio_rois_embeds = einops.rearrange(spatio_rois_embeds, "(v s) c h w -> (s v) c h w", v=self.num_views, s=ns)

        # 通过 ids 将 cls_image_embeds 对应到每个样本 ID
        cls_image_embeds = cls_image_embeds[ids]

        # back to sequence
        bv = spatio_rois_embeds.shape[0]
        spatio_rois_embeds = spatio_rois_embeds.permute(0, 2, 3, 1).reshape(bv, -1, c)
        rois_embeds = torch.cat([cls_image_embeds, spatio_rois_embeds], 1)
        # 返回包含所有视角的 rois_embeds，其中包含了 cls_image_embeds 和对齐后的空间嵌入。
        return rois_embeds
    


    def roi_align_global(self, embeds, region_bboxes):
        # prepare cls image embeds and spatio image embeddings
        # 准备分类图像嵌入和空间图像嵌入
        # 将嵌入张量的第一个元素（通常是分类嵌入）提取到 cls_image_embeds 中，
        # 其余元素（空间图像嵌入）提取到 spatio_image_embeds 中。
        spatio_image_embeds = embeds[:, 1:]
        cls_image_embeds = embeds[:, 0][:, None]
        b, hw, c = spatio_image_embeds.shape 
        ns = int(b/self.num_views)
        h, w = int(math.sqrt(hw)), int(math.sqrt(hw))
        spatio_image_embeds = spatio_image_embeds.reshape(b, h, w, c).permute(0, 3, 1, 2)  # [batch_size, channels, height, width]

        # extract roi features
        bboxes = region_bboxes
        ids = torch.arange(len(bboxes)).to(bboxes).to(torch.int64)
        rois = torch.cat([ids[:, None], bboxes], -1)

        # 从 spatio_image_embeds 中提取出 rois 指定的区域嵌入，存入 spatio_rois_embeds 中
        spatio_rois_embeds = self._roi_align(spatio_image_embeds, rois)

        # alignment
        spatio_rois_embeds = einops.rearrange(spatio_rois_embeds, "(s v) c h w -> v s c h w", v=self.num_views, s=ns)
        # target：提取除最后一个视角之外的所有视角嵌入。
        target = spatio_rois_embeds[:-1].reshape(-1, c, h, w)
        # source：将最后一个视角嵌入复制多次，与 target 对齐
        source = spatio_rois_embeds[-1:].repeat(self.num_views -1, 1, 1, 1, 1).reshape(-1, c, h, w)
        target = self.cvem_align(source, target)
        # 将第一个视角嵌入和对齐后的其他视角嵌入连接。
        spatio_rois_embeds = torch.cat([spatio_rois_embeds[0], target], dim=0)
        spatio_rois_embeds = einops.rearrange(spatio_rois_embeds, "(v s) c h w -> (s v) c h w", v=self.num_views, s=ns)

        # 通过 ids 将 cls_image_embeds 对应到每个样本 ID
        cls_image_embeds = cls_image_embeds[ids]

        # back to sequence
        bv = spatio_rois_embeds.shape[0]
        spatio_rois_embeds = spatio_rois_embeds.permute(0, 2, 3, 1).reshape(bv, -1, c)
        rois_embeds = torch.cat([cls_image_embeds, spatio_rois_embeds], 1)
        # 返回包含所有视角的 rois_embeds，其中包含了 cls_image_embeds 和对齐后的空间嵌入。
        return rois_embeds

    # 对输入的图像样本和嵌入特征进行级联视角嵌入处理。
    # 具体来说，它从样本的区域图像中提取感兴趣区域（ROI）的嵌入特征，
    # 并将这些特征进行重排列和非线性变换（通过多层感知机 cvem_mlp），以便用于后续处理
    def cvem_forward(self, samples, embeds):
        # 提取样本信息
        ns, nv, c, h, w = samples["cascade_region_images"].shape

        region_bboxes = samples["cascade_region_bboxes"].reshape(-1, 4)

        # 提取并对齐嵌入特征
        visual_embeds = self.roi_align(embeds, region_bboxes)
        # 将视觉嵌入的形状调整为 (s v) l c，其中 s 是样本数，v 是视角数，l 是序列长度，c 是通道数
        # 这里的 s 是样本数，v 是视角数，l 是序列长度，c 是通道数
        # 通过 einops 库的 rearrange 函数将视觉嵌入的形状调整为 s l (v c)
        visual_embeds = einops.rearrange(visual_embeds, "(s v) l c -> s l (v c)", v=nv, s=ns)

        # 非线性变换
        visual_embeds = self.cvem_mlp(visual_embeds)

        return visual_embeds

    # def cvem_forward(self, samples, embeds):
    #     # 提取样本信息
    #     ns, nv, c, h, w = samples["cascade_region_images"].shape

    #     if self.training:
    #         region_bboxes = samples["cascade_region_bboxes"].reshape(-1, 4)
    #         # 提取并对齐嵌入特征
    #         visual_embeds = self.roi_align(embeds, region_bboxes)
    #         # 将视觉嵌入的形状调整为 (s v) l c，其中 s 是样本数，v 是视角数，l 是序列长度，c 是通道数
    #         # 这里的 s 是样本数，v 是视角数，l 是序列长度，c 是通道数
    #         # 通过 einops 库的 rearrange 函数将视觉嵌入的形状调整为 s l (v c)
    #         visual_embeds = einops.rearrange(visual_embeds, "(s v) l c -> s l (v c)", v=nv, s=ns)

    #     else:
    #         # 获取 cascade_region_bboxes 的第一个值
    #         cascade_region_bboxes= samples["cascade_region_bboxes"]
    #         first_bbox = cascade_region_bboxes[:, 0, :].unsqueeze(1)  # 提取第一个值并保持维度

    #         # 将第一个值复制到所有位置
    #         cascade_region_bboxes = first_bbox.repeat(1, cascade_region_bboxes.size(1), 1)

    #         # 重新调整形状为 (-1, 4)
    #         region_bboxes = cascade_region_bboxes.reshape(-1, 4)

    #         # 将视觉嵌入直接调整为 (s v) l c 的形式
    #         visual_embeds = einops.rearrange(embeds, "(s v) l c -> s l (v c)", v=nv, s=ns)

    #     # 非线性变换
    #     visual_embeds = self.cvem_mlp(visual_embeds)

    #     return visual_embeds
    

    def cvem_forward_global(self, samples, embeds):
        # 提取样本信息
        ns, nv, c, h, w = samples["cascade_region_images"].shape

        region_bboxes = samples["cascade_region_bboxes"].reshape(-1, 4)
        # 提取并对齐嵌入特征
        visual_embeds = self.roi_align_global(embeds, region_bboxes)
        # 将视觉嵌入的形状调整为 (s v) l c，其中 s 是样本数，v 是视角数，l 是序列长度，c 是通道数
        # 这里的 s 是样本数，v 是视角数，l 是序列长度，c 是通道数
        # 通过 einops 库的 rearrange 函数将视觉嵌入的形状调整为 s l (v c)
        visual_embeds = einops.rearrange(visual_embeds, "(s v) l c -> s l (v c)", v=nv, s=ns)
        # 非线性变换
        visual_embeds = self.cvem_mlp(visual_embeds)

        return visual_embeds
    
    # 在模型的标签嵌入（tag embedding）模块中对视觉特征和文本标签进行匹配，从而为输入样本预测标签。
    # 函数通过视觉和文本嵌入的匹配得分生成标签预测，并根据是否处于训练模式返回不同的输出。
    # 在训练模式下，函数计算标签的损失值；在推理模式下，返回预测的标签。
    # samples：包含输入样本的标签数据。embeds：视觉嵌入特征。
    def tag_forward(self, samples, embeds):
        # 获取标签预测的阈值 tag_thr，用于推理阶段的标签筛选，默认为 0.7
        tag_thr = self.kwargs.get("tag_thr", 0.7)
        bs = len(embeds)
        # object_atts张量与视觉嵌入 embeds 的尺寸一致，对象标签的注意力掩码，初始化为 1
        object_atts = torch.ones(embeds.size()[:-1], dtype=torch.long).to(embeds.device)

        # 使用 tag_vision_proj 投影视觉嵌入特征 embeds，使视觉特征和文本标签特征可以在同一空间中匹配。
        tag_vision_embeds = self.tag_vision_proj(embeds)
        # 将模型的 clip_embeds 通过 tag_text_proj 投影，生成文本标签的嵌入特征，
        # 并在批量维度上进行扩展和复制，使其与视觉嵌入特征的批量大小匹配
        tag_text_embeds = self.tag_text_proj(self.clip_embeds)
        tag_text_embeds = tag_text_embeds.unsqueeze(0).repeat(bs, 1, 1)

        # 标签嵌入匹配和预测
        tag_embeds = self.tag_head(
            encoder_embeds=tag_text_embeds, # 文本标签的嵌入
            encoder_hidden_states=tag_vision_embeds, # 视觉嵌入特征
            encoder_attention_mask=object_atts,
            return_dict=False,
            mode='tagging',
        )
        # 通过 tag_fc 将标签嵌入进一步投影得到分类的 tag_logits
        tag_logits = self.tag_fc(tag_embeds[0]).squeeze(-1)

        if self.training:
            # 从 samples 中获取标签信息 tags 并截取前 num_tags 标签，将正负标签信息叠加
            tags = samples["tags"].to(torch.long)
            tags = (tags[:, :self.num_tags] + tags[:, self.num_tags:]).clip(max=1,min=0)
            # 使用 tag_loss_function 计算标签的分类损失，并乘以 tag_weight
            loss_tag = self.tag_loss_function(tag_logits, tags) * self.tag_weight
            return loss_tag
        else:
            # 使用 sigmoid 激活函数对 tag_logits 进行归一化
            tag_scores = tag_logits.sigmoid()
            # 筛选 tag_scores 大于阈值 tag_thr 的标签索引，生成 tag_idxs
            tag_idxs = (tag_scores > tag_thr).to(torch.long)
            tags = [[self.tag_list[tag_idx] for tag_idx in torch.nonzero(tag_idxs[bz_idx][:self.num_tags])]
                     for bz_idx in range(len(tag_idxs))]
            # 预测标签存储在 samples["pred_tags"]
            samples["pred_tags"] = tags
            return tags

    # 对输入样本的视觉特征进行属性预测。该函数在训练和推理模式下执行不同的操作：
    # 在训练模式下，它计算标签和文本之间的相似度并使用对比学习损失；
    # 在推理模式下，它返回每个样本的属性预测结果
    def att_forward(self, samples, embeds):
        bs = len(embeds)

        att_vision_embeds = self.attr_vision_proj(embeds)

        if self.training:
            att_text_embeds = self.attr_text_proj(self.encode_text(samples["caps"]))

            att_vision_embeds_all = concat_all_gather(
                att_vision_embeds)  # [batch_size*num_gpu, num_query_tokens, embed_dim]
            att_text_embeds_all = concat_all_gather(att_text_embeds)  # [batch_size*num_gpu, embed_dim]

            sim_i2t_embeds = self.attr_head(
                encoder_embeds=att_text_embeds.unsqueeze(0).repeat(len(att_vision_embeds_all), 1, 1),
                encoder_hidden_states=att_vision_embeds_all,
                encoder_attention_mask=torch.ones(att_vision_embeds_all.size()[:-1], dtype=torch.long).to(embeds.device),
                return_dict=False,
                mode='tagging',
            )
            sim_i2t = self.attr_fc(F.normalize(sim_i2t_embeds[0], dim=-1)).squeeze(-1).permute(1, 0)

            sim_t2i_embeds = self.attr_head(
                encoder_embeds=att_text_embeds_all.unsqueeze(0).repeat(len(att_vision_embeds), 1, 1),
                encoder_hidden_states=att_vision_embeds,
                encoder_attention_mask=torch.ones(att_vision_embeds.size()[:-1], dtype=torch.long).to(embeds.device),
                return_dict=False,
                mode='tagging',
            )
            sim_t2i = self.attr_fc(F.normalize(sim_t2i_embeds[0], dim=-1)).squeeze(-1)

            # try:
            #     labels = 2 * torch.eye(bs, device=sim_i2t.device) - 1
            #     rank = dist.get_rank()
            #     pad_labels = -torch.ones_like(sim_i2t).to(sim_i2t)
            #     pad_labels[:, (rank * bs):(rank * bs + bs)] = labels
            # except:
            #     pad_labels = 2 * torch.eye(bs, device=sim_i2t.device) - 1

            # 3.11 13:11 修正
            # 直接生成对角线标签
            labels = 2 * torch.eye(bs, device=sim_i2t.device) - 1

            # 在单 GPU 下不涉及 rank，直接创建 pad_labels
            pad_labels = -torch.ones_like(sim_i2t).to(sim_i2t)
            pad_labels[:, :bs] = labels

            logits_i2t = sim_i2t * self.attr_t.exp() + self.attr_b
            loss_att_i2t = -torch.sum(F.logsigmoid(pad_labels * logits_i2t)) / bs

            logits_t2i = sim_t2i * self.attr_t.exp() + self.attr_b
            loss_att_t2i = -torch.sum(F.logsigmoid(pad_labels * logits_t2i)) / bs

            loss_att = (loss_att_i2t + loss_att_t2i) / 2

            return loss_att * self.attr_weight
        else:
            try:
                att_text_embeds = self.attr_text_proj(self.att_embeds.to(self.device))
                sim_i2t_embeds = self.attr_head(
                    encoder_embeds=att_text_embeds.unsqueeze(0).repeat(len(att_vision_embeds), 1, 1),
                    encoder_hidden_states=att_vision_embeds,
                    encoder_attention_mask=torch.ones(att_vision_embeds.size()[:-1], dtype=torch.long).to(embeds.device),
                    return_dict=False,
                    mode='tagging',
                )
                sim_i2t = self.attr_fc(F.normalize(sim_i2t_embeds[0], dim=-1)).squeeze(-1).sigmoid()

                x_attrs_syn = sim_i2t.split(self.att_len_synonyms, dim=1)
                x_attrs_maxsyn = []
                x_attrs_idxsyn = []
                for x_syn in x_attrs_syn:
                    xmax_val, xmax_idx = x_syn.max(axis=1)
                    x_attrs_maxsyn.append(xmax_val)
                    x_attrs_idxsyn.append(xmax_idx)
                attrs = torch.stack(x_attrs_maxsyn, axis=1)
                attrs = attrs.tolist()
            except:
                attrs = [[0]*len(self.att_len_synonyms)]*bs
            return attrs

    # 通过视觉嵌入和预定义的类嵌入（ov_embeds）来计算每个样本的类别相似度分数，并返回相似度分数列表
    def ov_forward(self, samples, embeds):
        att_vision_embeds = self.attr_vision_proj(embeds)
        att_text_embeds = self.attr_text_proj(self.ov_embeds.to(self.device))
        sim_i2t_embeds = self.attr_head(
            encoder_embeds=att_text_embeds.unsqueeze(0).repeat(len(att_vision_embeds), 1, 1),
            encoder_hidden_states=att_vision_embeds,
            encoder_attention_mask=torch.ones(att_vision_embeds.size()[:-1], dtype=torch.long).to(embeds.device),
            return_dict=False,
            mode='tagging',
        )
        sim_i2t = self.attr_fc(F.normalize(sim_i2t_embeds[0], dim=-1)).squeeze(-1)

        clss = sim_i2t.detach().cpu().tolist()
        return clss

    
    
    
    # 通过一个语言模型（T5模型）生成或评估与视觉嵌入和控制词关联的文本描述。
    # 函数在训练模式和推理模式下分别计算损失或生成文本描述。
    def llm_forward(self, samples, embeds):

        # logging.info("samples中的Keys值: %s", samples.keys())
        # for key, value in samples.items():
        #     if isinstance(value, torch.Tensor):  # 如果是张量，记录形状和部分值
        #         logging.info(f"{key}: shape={value.shape},value={value[:5]}")  # 记录前5个元素
        #     elif isinstance(value, list):  # 如果是列表，记录长度和部分值
        #         logging.info(f"{key}: length={len(value)}",value={value})  # 记录前5个元素
        #     else:  # 其他类型，直接记录值
        #         logging.info(f"{key}: value={value}")
        
        # 控制词嵌入
        control_words=samples.get("cap_control_words", [""])

        # 获取控制词并使用 T5 的分词器进行编码生成 control_tokens，用于调整模型生成的文本风格
        control_tokens = self.t5_tokenizer(
            control_words,
            padding="longest",
            truncation=True,
            max_length=self.max_txt_len,
            return_tensors="pt",
        ).to(self.device)
        control_embeds = self.t5_model.encoder.embed_tokens(control_tokens.input_ids) + self.cem_memory

        # 假设 samples["bbox"] 是 tensor 或 list，需要转为字符串列表
        bboxes = samples.get("bbox", []) 

        
        # 准备模型输入嵌入
        # 将视觉嵌入 embeds 投影为 T5 的输入格式并合并控制嵌入
        inputs_t5 = self.t5_proj(embeds)
        atts_t5 = torch.ones(inputs_t5.size()[:-1], dtype=torch.long).to(self.device)
        # 生成注意力掩码 encoder_atts，保证视觉和控制嵌入均有有效的注意力
        encoder_atts = torch.cat([atts_t5, control_tokens.attention_mask], dim=1)
        inputs_embeds = torch.cat([inputs_t5, control_embeds], dim=1)
        # # 拼接 Attention Masks
        # encoder_atts = torch.cat([
        #     task_tokens.attention_mask, 
        #     spatial_tokens.attention_mask, 
        #     atts_t5, 
        #     control_tokens.attention_mask
        # ], dim=1)
        # inputs_embeds = torch.cat([inputs_t5, control_embeds], dim=1)
        # logging.info("samples[caps]: %s",samples["caps"])

        # 训练模式
        if self.training:
            # 对目标文本描述 samples["caps"] 进行分词，并生成模型训练所需的输出 tokens
            output_tokens = self.t5_tokenizer(
                samples["caps"],
                padding="longest",
                truncation=True,
                max_length=self.max_txt_len,
                return_tensors="pt",
            ).to(inputs_embeds.device)

            # 将 pad tokens 的位置设置为 -100，这样可以在计算损失时忽略填充部分
            targets = output_tokens.input_ids.masked_fill(
                output_tokens.input_ids == self.t5_tokenizer.pad_token_id, -100)

            
            # 将视觉和控制嵌入以及目标文本嵌入输入 T5 模型，计算文本生成的损失
            outputs = self.t5_model(
                inputs_embeds=inputs_embeds,
                attention_mask=encoder_atts,
                decoder_attention_mask=output_tokens.attention_mask,
                return_dict=True,
                labels=targets,
            )
            loss_llm = outputs.loss
            return loss_llm
        # 推理模式
        else:
            # 构造生成文本的超参数 llm_kwargs
            # repetition_penalty=1.5 强力减少重复
            # length_penalty=1.0 保持句子长度自然
            # no_repeat_ngram_size=3 限制重复的三词短语
            # early_stopping=True 提前终止避免拖长重复
            llm_kwargs = {
                "do_sample": False,
                "num_beams": self.kwargs.get("num_beams", 5),
                "max_new_tokens": self.kwargs.get("max_new_tokens", 50),
                "min_length": self.kwargs.get("min_length", 1),
                "length_penalty": self.kwargs.get("length_penalty", 1),
                "repetition_penalty": self.kwargs.get("repetition_penalty", 1.5),
                "num_return_sequences": self.kwargs.get("num_return_sequences", 1),
                "top_p": self.kwargs.get("top_p", None),
                "temperature": self.kwargs.get("temperature", None),
                "no_repeat_ngram_size": 3,
                "early_stopping": False,}
            
            # 移除未指定的可选参数，以免干扰生成流程
            keys_to_pop = [key for key, value in llm_kwargs.items() if value is None]
            for key in keys_to_pop:
                llm_kwargs.pop(key)

            

            # 使用 generate 函数生成文本序列并输出生成的概率分数
            outputs = self.t5_model.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=encoder_atts,
                output_scores=True,
                return_dict_in_generate=True,
                **llm_kwargs
            )
            # 获取生成的序列和对应的分数，计算生成序列的概率分数，并格式化输出
            sequences = outputs["sequences"]
            scores = outputs["sequences_scores"]
            scores = torch.exp(scores)
            l = sequences.shape[1]
            sequences = sequences.reshape(-1, l)
            scores = scores.reshape(-1).cpu().numpy().tolist()
            # 解码生成的序列 sequences 为人类可读的文本描述 captions
            captions = self.t5_tokenizer.batch_decode(
                sequences, skip_special_tokens=True
            )

            if self._apply_lemmatizer:
                captions = self._lemmatize(captions)


            return {"scores": scores, "caps": captions}

    def llm_forward_global(self, samples, embeds):

        # 控制词嵌入
        control_words=samples.get("cap_control_words", [""])

        # 获取控制词并使用 T5 的分词器进行编码生成 control_tokens，用于调整模型生成的文本风格
        control_tokens = self.t5_tokenizer(
            control_words,
            padding="longest",
            truncation=True,
            max_length=self.max_txt_len,
            return_tensors="pt",
        ).to(self.device)
        control_embeds = self.t5_model.encoder.embed_tokens(control_tokens.input_ids) + self.cem_memory

        # 准备模型输入嵌入
        # 将视觉嵌入 embeds 投影为 T5 的输入格式并合并控制嵌入
        inputs_t5 = self.t5_proj(embeds)
        atts_t5 = torch.ones(inputs_t5.size()[:-1], dtype=torch.long).to(self.device)
        # 生成注意力掩码 encoder_atts，保证视觉和控制嵌入均有有效的注意力
        encoder_atts = torch.cat([atts_t5, control_tokens.attention_mask], dim=1)
        inputs_embeds = torch.cat([inputs_t5, control_embeds], dim=1)
        # logging.info("samples[caps]: %s",samples["caps"])

        # 训练模式
        if self.training:
            # 对目标文本描述 samples["caps"] 进行分词，并生成模型训练所需的输出 tokens
            output_tokens = self.t5_tokenizer(
                samples["global_cap"],
                padding="longest",
                truncation=True,
                max_length=self.max_txt_len,
                return_tensors="pt",
            ).to(inputs_embeds.device)

            # 将 pad tokens 的位置设置为 -100，这样可以在计算损失时忽略填充部分
            targets = output_tokens.input_ids.masked_fill(
                output_tokens.input_ids == self.t5_tokenizer.pad_token_id, -100)
            
            # 将视觉和控制嵌入以及目标文本嵌入输入 T5 模型，计算文本生成的损失
            outputs = self.t5_model(
                inputs_embeds=inputs_embeds,
                attention_mask=encoder_atts,
                decoder_attention_mask=output_tokens.attention_mask,
                return_dict=True,
                labels=targets,
            )
            loss_llm = outputs.loss
            return loss_llm
        # 推理模式
        else:
            # 构造生成文本的超参数 llm_kwargs
            # repetition_penalty=1.5 强力减少重复
            # length_penalty=1.0 保持句子长度自然
            # no_repeat_ngram_size=3 限制重复的三词短语
            # early_stopping=True 提前终止避免拖长重复
            llm_kwargs = {
                "do_sample": False,
                "num_beams": self.kwargs.get("num_beams", 5),
                "max_new_tokens": self.kwargs.get("max_new_tokens", 50),
                "min_length": self.kwargs.get("min_length", 1),
                "length_penalty": self.kwargs.get("length_penalty", 1),
                "repetition_penalty": self.kwargs.get("repetition_penalty", 1.5),
                "num_return_sequences": self.kwargs.get("num_return_sequences", 1),
                "top_p": self.kwargs.get("top_p", None),
                "temperature": self.kwargs.get("temperature", None),
                "no_repeat_ngram_size": 3,
                "early_stopping": False,}
            
            # 移除未指定的可选参数，以免干扰生成流程
            keys_to_pop = [key for key, value in llm_kwargs.items() if value is None]
            for key in keys_to_pop:
                llm_kwargs.pop(key)

            # 使用 Soft Prompt 
            batch_size = inputs_embeds.size(0)  # 获取批量大小

            # 使用 Hard Prompt
            hard_prompt = [self.kwargs.get("prompt", [""])] # 从 kwargs 获取 Hard Prompt
            hard_prompt=hard_prompt * batch_size  # 扩展到批量大小
            hard_prompt_tokens = self.t5_tokenizer(
                hard_prompt,
                padding="longest",
                truncation=True,
                max_length=self.max_txt_len,
                return_tensors="pt",
            ).to(self.device)
            hard_prompt_embeds = self.t5_model.encoder.embed_tokens(hard_prompt_tokens.input_ids)
            hard_prompt_atts = hard_prompt_tokens.attention_mask
            
            #3. 拼接 Soft Prompt和视觉嵌入
            inputs_embeds = torch.cat([hard_prompt_embeds, inputs_embeds], dim=1)

            # 4. 更新注意力掩码
            encoder_atts = torch.cat([hard_prompt_atts, encoder_atts], dim=1)
            

            # 使用 generate 函数生成文本序列并输出生成的概率分数
            outputs = self.t5_model.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=encoder_atts,
                output_scores=True,
                return_dict_in_generate=True,
                **llm_kwargs
            )
            # 获取生成的序列和对应的分数，计算生成序列的概率分数，并格式化输出
            sequences = outputs["sequences"]
            scores = outputs["sequences_scores"]
            scores = torch.exp(scores)
            l = sequences.shape[1]
            sequences = sequences.reshape(-1, l)
            scores = scores.reshape(-1).cpu().numpy().tolist()
            # 解码生成的序列 sequences 为人类可读的文本描述 captions
            captions = self.t5_tokenizer.batch_decode(
                sequences, skip_special_tokens=True
            )

            if self._apply_lemmatizer:
                captions = self._lemmatize(captions)

            return {"scores": scores, "global_cap": captions}
    
    
    
    # 从输入样本的描述文本（captions）中提取关键信息，以构建与标签和控制词相关的结构。
    def parse_sentence(self, samples, tags=None):
        if self.training:
            # attribute extraction属性模板提取
            # 从每个描述文本中提取与属性模板相关的关键词，
            # 并基于同义词映射 (syn2template) 为每个样本构建一个位置模板列表 pos_templates_all，
            # 然后将其添加到样本的属性模板字段中
            pos_templates_all = []
            for bz_idx, cap in enumerate(samples["caps"]):
                pos_syns = [syn for syn in self.syn2template if syn in cap]
                pos_templates = []
                for pos_syn in pos_syns:
                    pos_templates.extend(self.syn2template[pos_syn])
                pos_templates_all.append(pos_templates)
            samples["attr_pos_templates"] = pos_templates_all

            # control word extraction控制词提取
            # 使用 TextBlob 对每个描述文本进行词性标注，
            # 提取名词（NN）和形容词（JJ）构成的词组，存储在 words 中。
            # 如果提取失败或找不到信息词，使用空字符串代替
            control_words = []
            full_drop_ratio = self.kwargs.get("full_drop_ratio", 0.5)
            drop_ratio = self.kwargs.get("drop_ratio", 0.5)
            for bz_idx, cap in enumerate(samples["caps"]):
                try:
                    s2 = TextBlob(cap).tags
                    tokens = [el[0] for el in s2]
                    infowords = [name for name, value in s2 if ("NN" in value) or ("JJ" in value)]
                    nouns = [name for name, value in s2 if ("NN" in value)]
                    if len(infowords) > 0:
                        words = []
                        for word in infowords:
                            st_idx = tokens.index(word)
                            ed_idx = st_idx + 1
                            while (ed_idx < len(tokens)) and (tokens[ed_idx] in nouns):
                                ed_idx = ed_idx + 1
                            word = " ".join(tokens[st_idx:ed_idx])
                            words.append(word)
                    else:
                        words = [""]
                except:
                    words = [""]
                # 标签组合与控制词生成
                # 将与标签相关的词和信息词组合为唯一的 tags 列表
                tag_idxs = samples["tags"][:, :2*self.num_tags]
                stags = [self.tag_list[tag_idx] for tag_idx in torch.nonzero(tag_idxs[bz_idx][:self.num_tags])]
                otags = [self.tag_list[tag_idx] for tag_idx in torch.nonzero(tag_idxs[bz_idx][self.num_tags:])]
                tags = stags + otags + words
                tags = list(set(tags))

                # 根据 full_drop_ratio 和 drop_ratio 控制词的随机丢弃，并将控制词组合成 control_word 字符串。
                l = len(tags)
                if np.random.uniform(0, 1) < full_drop_ratio:
                    control_word = ""
                else:
                    if l == 0:
                        control_word = ""
                    else:
                        sl = torch.from_numpy(np.random.uniform(0, 1, l) > drop_ratio)
                        control_word = [tags[tag_idx] for tag_idx in torch.nonzero(sl)]
                        random.shuffle(control_word)
                        control_word = ",".join(control_word)
                control_words.append(control_word + "|")
            samples["cap_control_words"] = control_words
        else:
            # control word extraction控制词提取
            control_words = []
            # 从 samples 中提取预测标签 pred_tags 或使用输入 tags
            tags = samples.get("pred_tags", tags)
            first_word_control = self.kwargs.get("first_word_control", False)
            # 如果启用了 first_word_control 选项，则提取每个句子的第一个信息词，并将其与 tags 组合。
            if first_word_control:
                first_words = []
                for bz_idx, cap in enumerate(samples["caps"]):
                    try:
                        s2 = TextBlob(cap).tags
                        tokens = [el[0] for el in s2]
                        infowords = [name for name, value in s2 if ("NN" in value) or ("JJ" in value)]
                        nouns = [name for name, value in s2 if ("NN" in value)]
                        if len(infowords) > 0:
                            words = []
                            for word in infowords:
                                st_idx = tokens.index(word)
                                ed_idx = st_idx + 1
                                while (ed_idx < len(tokens)) and (tokens[ed_idx] in nouns):
                                    ed_idx = ed_idx + 1
                                word = " ".join(tokens[st_idx:ed_idx])
                                words.append(word)
                        else:
                            words = []
                    except:
                        words = []
                    if len(words) > 0:
                        first_word = [words[0]]
                    else:
                        first_word = []
                    first_words.append(first_word)
                tags = [fword + tag for fword, tag in zip(first_words, tags)]
            # 使用控制词 controls 和标签 tags 创建唯一的控制词字符串 control_word 并将其添加到样本中。
            controls = samples.get("controls", None)
            if controls is not None:
                tags = [control + tag for control, tag in zip(controls, tags)]
            for control_tag in tags:
                control_tag = list(set(control_tag))
                control_word = ",".join(control_tag)
                control_words.append(control_word + "|")
            samples["cap_control_words"] = control_words


    # 在模型中执行前向传播计算，
    # 输入为 samples（包含图像和文本数据的批次），输出是损失值的字典，用于监督模型的训练
    def forward(self, samples):
        cascade_region_images = samples["cascade_region_images"] # cascade_region_images 是样本中的多区域图像张量[batch_size, num_views, channels, height, width]
        ns, nv, c, h, w = cascade_region_images.shape
        image = cascade_region_images.reshape(-1, c, h, w) # 重新整形为 [batch_size * num_views, channels, height, width] 以适配视觉编码器输入格式
             
        # 视觉特征编码
        # 使用 self.visual_encoder 提取图像特征（embeddings），
        # 然后通过 self.ln_vision 进行特征正则化，提升特征的稳定性和可区分性
        with self.maybe_autocast(dtype=torch.float16): # maybe_autocast 使用混合精度计算，以减少显存使用和加速计算
            embeds = self.ln_vision(self.visual_encoder(image))


        # 视觉嵌入（visual embeddings）生成
        # 调用 cvem_forward（另一函数）生成视觉嵌入 visual_embeds。
        # 创建 object_atts 掩码，用于指示视觉嵌入中哪些位置应被注意力机制关注
        visual_embeds = self.cvem_forward(samples, embeds)
        object_atts = torch.ones(visual_embeds.size()[:-1], dtype=torch.long).to(
            image.device
        )
        
        # 查询（query）生成
        # 使用 query_tokens 作为查询嵌入，
        # 通过 Qformer.bert 编码器进行进一步特征处理，
        # 将视觉嵌入与查询嵌入结合，以获取 query_output
        query_tokens = self.query_tokens.expand(visual_embeds.shape[0], -1, -1)
        query_output = self.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states=visual_embeds,
            encoder_attention_mask=object_atts,
            return_dict=True,
        )
        # 解析句子
        # 调用 parse_sentence 提取样本中句子或描述文本的控制词和标签，便于后续损失计算模块的输入处理
        self.parse_sentence(samples)

        
        # global
        # 视觉嵌入（visual embeddings）生成
        # 调用 cvem_forward（另一函数）生成视觉嵌入 visual_embeds。
        # 创建 object_atts 掩码，用于指示视觉嵌入中哪些位置应被注意力机制关注
        visual_embeds_global = self.cvem_forward_global(samples, embeds)
        object_atts_global = torch.ones(visual_embeds_global.size()[:-1], dtype=torch.long).to(
            image.device
        )
        
        # 查询（query）生成
        # 使用 query_tokens 作为查询嵌入，
        # 通过 Qformer.bert 编码器进行进一步特征处理，
        # 将视觉嵌入与查询嵌入结合，以获取 query_output
        query_tokens_global = self.query_tokens.expand(visual_embeds_global.shape[0], -1, -1)
        query_output_global = self.Qformer.bert(
            query_embeds=query_tokens_global,
            encoder_hidden_states=visual_embeds_global,
            encoder_attention_mask=object_atts_global,
            return_dict=True,
        )

        
        
        
        # 损失计算
        # 这些损失计算模块利用 query_output.last_hidden_state 作为输入特征
        with self.maybe_autocast(dtype=torch.bfloat16):
            loss_tag = self.tag_forward(samples, query_output.last_hidden_state) # 通过 tag_forward 函数计算标签生成的损失
            loss_att = self.att_forward(samples, query_output.last_hidden_state) # 通过 att_forward 函数计算属性注意力损失
            loss_llm = self.llm_forward(samples, query_output.last_hidden_state) # 通过 llm_forward 函数计算语言模型的损失
            loss_global = self.llm_forward_global(samples,query_output_global.last_hidden_state) # 通过 llm_forward_global 函数计算全局描述的损失

            return {"loss": loss_llm + loss_tag + loss_att+loss_global,
                    "loss_llm": loss_llm.detach(),
                    "loss_tag": loss_tag.detach(),
                    "loss_att": loss_att.detach(),
                    "loss_global": loss_global.detach()}

        
    # 用于在推理阶段生成预测答案，
    # 根据输入样本 samples 提取图像和文本信息，
    # 然后通过各个特征处理和推理模块生成描述、评分、标签和分类结果
    # def predict_answers_inference(
    #         self,
    #         samples,
    #         *args,
    #         **kwargs,
    # ):
    #     # 判断样本大小并选择推理方法
    #     split_size = int(self.kwargs.get("split_size", 20))
    #     l_samples = len(samples["ids"]) 
    #     # 检查样本数量 l_samples 是否超过指定的 split_size
    #     # 若样本数量超过 split_size，则使用 predict_answers_memory_efficient 方法，以减少内存消耗。
    #     # 若不超过 split_size，则继续执行后续步骤
    #     print("l_samples:", l_samples)
    #     print("split_size:", split_size)
    #     if l_samples > split_size:
    #         return self.predict_answers_memory_efficient(samples, *args, **kwargs)

    #     # 图像预处理
    #     cascade_region_images = samples["cascade_region_images"]
    #     ns, nv, c, h, w = cascade_region_images.shape
    #     image = cascade_region_images.reshape(-1, c, h, w)

        
    #     # 视觉特征编码
    #     with self.maybe_autocast(dtype=torch.float16):
    #         embeds = self.ln_vision(self.visual_encoder(image))

    #     # 生成视觉嵌入
    #     visual_embeds = self.cvem_forward_inference(samples, embeds.to(torch.float32))
    #     object_atts = torch.ones(visual_embeds.size()[:-1], dtype=torch.long).to(
    #         image.device
    #     )
    #     query_tokens = self.query_tokens.expand(visual_embeds.shape[0], -1, -1)
    #     query_output = self.Qformer.bert(
    #         query_embeds=query_tokens,
    #         encoder_hidden_states=visual_embeds,
    #         encoder_attention_mask=object_atts,
    #         return_dict=True,
    #     )
 
    #     # 各模块推理
    #     with self.maybe_autocast(dtype=torch.bfloat16):
    #         tags = self.tag_forward(samples, query_output.last_hidden_state) # 生成标签 tags
    #         atts = self.att_forward(samples, query_output.last_hidden_state) # 生成属性 atts
    #         clss = self.ov_forward(samples, query_output.last_hidden_state) # 进行分类并生成结果 clss
    #         self.parse_sentence(samples, tags) # 提取控制词或标签用于进一步生成描述
    #         caps = self.llm_forward(samples, query_output.last_hidden_state) # 生成语言模型描述和评分结果 caps
        
    #     output = []
    #     for id, caption, score, tag, att, cls  in zip(samples["ids"], caps["caps"], caps["scores"], tags, atts, clss):
    #         output.append(
    #             {"id": id, "caption": caption, "score": score, "tag_set1": tag, "tag_set2": tag, "attr": att, "cls": cls}
    #         )
    #     return output
    #     # # 各模块推理
    #     # with self.maybe_autocast(dtype=torch.bfloat16):
    #     #     self.parse_sentence(samples, "null") # 提取控制词或标签用于进一步生成描述
    #     #     caps = self.llm_forward(samples, query_output.last_hidden_state) # 生成语言模型描述和评分结果 caps

    #     # output = []
    #     # for id, caption, score in zip(samples["ids"], caps["caps"], caps["scores"]):
    #     #     output.append(
    #     #         {"id": id, "caption": caption, "score": score}
    #     #     )
    #     # return output

      
    def predict_answers(
            self,
            samples,
            *args,
            **kwargs,
    ):
        # 判断样本大小并选择推理方法
        split_size = int(self.kwargs.get("split_size", 20))
        l_samples = len(samples["ids"]) 
        # 检查样本数量 l_samples 是否超过指定的 split_size
        # 若样本数量超过 split_size，则使用 predict_answers_memory_efficient 方法，以减少内存消耗。
        # 若不超过 split_size，则继续执行后续步骤
        # print("l_samples:", l_samples)
        # print("split_size:", split_size)
        if l_samples > split_size:
            return self.predict_answers_memory_efficient(samples, *args, **kwargs)

        # 图像预处理
        cascade_region_images = samples["cascade_region_images"]
        ns, nv, c, h, w = cascade_region_images.shape

        # # 将所有视图都替换为最后一个视图
        # last_view = cascade_region_images[:, -1, :, :, :].unsqueeze(1)  # 提取最后一个视图，形状为 [batch_size, 1, channels, height, width]
        # cascade_region_images = last_view.repeat(1, nv, 1, 1, 1)  # 将最后一个视图复制 nv 次，形状为 [batch_size, num_views, channels, height, width]

        # 继续后续处理
        image = cascade_region_images.reshape(-1, c, h, w)  # 重新整形为 [batch_size * num_views, channels, height, width]    
        
        # 视觉特征编码
        with self.maybe_autocast(dtype=torch.float16):
            embeds = self.ln_vision(self.visual_encoder(image))

        # 生成视觉嵌入
        visual_embeds = self.cvem_forward(samples, embeds.to(torch.float32))
        visual_embeds_global = self.cvem_forward_global(samples, embeds.to(torch.float32))

        # # 全局特征（每个样本最后一个视图的CLS token）
        # # 注意：embeds的shape为 [ns*nv, seq_len, C]，每ns个为一组
        # last_view_indices = torch.arange(ns) * nv + (nv - 1)
        # global_embed = embeds[last_view_indices, 0]  # [B, C]
        # global_embed = self.global_proj(global_embed)  # [B, D]


        object_atts = torch.ones(visual_embeds.size()[:-1], dtype=torch.long).to(
            image.device
        )
        query_tokens = self.query_tokens.expand(visual_embeds.shape[0], -1, -1)
        query_output = self.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states=visual_embeds,
            encoder_attention_mask=object_atts,
            return_dict=True,
        )

        
        object_atts_global = torch.ones(visual_embeds_global.size()[:-1], dtype=torch.long).to(
            image.device
        )
        query_tokens_global = self.query_tokens.expand(visual_embeds.shape[0], -1, -1)
        query_output_global = self.Qformer.bert(
            query_embeds=query_tokens_global,
            encoder_hidden_states=visual_embeds_global,
            encoder_attention_mask=object_atts_global,
            return_dict=True,
        )
 
        # 各模块推理
        with self.maybe_autocast(dtype=torch.bfloat16):
            tags = self.tag_forward(samples, query_output.last_hidden_state) # 生成标签 tags
            atts = self.att_forward(samples, query_output.last_hidden_state) # 生成属性 atts
            clss = self.ov_forward(samples, query_output.last_hidden_state) # 进行分类并生成结果 clss
            self.parse_sentence(samples, tags) # 提取控制词或标签用于进一步生成描述
            caps = self.llm_forward(samples, query_output.last_hidden_state) # 生成语言模型描述和评分结果 caps
            global_caps = self.llm_forward_global(samples,query_output_global.last_hidden_state) # 生成全局描述和评分结果 global_reports
        
        output = []
        for id, caption, score, tag, att, cls, global_cap in zip(samples["ids"], caps["caps"], caps["scores"], tags, atts, clss, global_caps["global_cap"]):
            # 检查 caption
            if not caption or (isinstance(caption, list) and len(caption) == 0):
                caption = [""]
            # 检查 global_report
            if not global_cap or (isinstance(global_cap, list) and len(global_cap) == 0):
                global_cap = [""]
            output.append(
                {"id": id, "caption": caption, "score": score, "tag_set1": tag, "tag_set2": tag, "attr": att, "cls": cls,"global_cap": global_cap+caption}
            )
            logging.info(f"样本的id和caption: id={id}, caption={caption}")
            logging.info(f"样本的global_cap: global_cap={global_cap}")
        return output

    

    # 主要用于处理大批量样本，将其分成多个小块，并对每个小块调用 predict_answers 进行推理，然后合并各小块的预测结果
    def predict_answers_memory_efficient(self, samples, *args, **kwargs):
        split_size = int(self.kwargs.get("split_size", 20)) # 获取 split_size，表示单块的样本最大数量
        l_samples = len(samples["ids"]) # 获取样本总数 l_samples
        chunk_samples = []
        # 划分样本块
        # 如果样本数量 l_samples 小于或等于 split_size，则直接将所有样本作为一个块处理
        if l_samples <= split_size:
            chunk_samples = [samples]
        # 否则，将样本索引分成多个小块，每块包含至多 split_size 个样本
        # 对于每个块，通过遍历样本的各字段将对应数据提取到小块字典 chunk_sample 中，并将该小块添加到 chunk_samples 列表
        else:
            idxs = torch.LongTensor(range(l_samples))
            chunk_idxs = torch.split(idxs, split_size_or_sections=split_size)
            for chunk_idx in chunk_idxs:
                chunk_sample = dict()
                for key, value in samples.items():
                    if len(value) != l_samples:
                        chunk_sample[key] = value
                    elif isinstance(value, list):
                        chunk_sample[key] = [value[idx] for idx in chunk_idx]
                    else:
                        chunk_sample[key] = value[chunk_idx]
                chunk_samples.append(chunk_sample)

        # 逐块推理并合并结果
        output = []
        for chunk_sample in chunk_samples:
            result = self.predict_answers(chunk_sample, *args, **kwargs)
            output.extend(result)

        return output

    
    # from_config是一个类方法，通常用于从配置字典 (cfg) 中实例化模型，并在需要时加载预训练权重
    @classmethod
    def from_config(cls, cfg):
        model = cls(**cfg) # 使用传入的配置字典 (cfg) 解包参数并创建类实例 model
        # 如果 cfg 中包含预训练权重的路径 (cfg.pretrained)，则调用 model.load_checkpoint() 加载预训练的权重文件
        if cfg.pretrained is not None:
            model.load_checkpoint(url_or_filename=cfg.pretrained)
        return model
