import copy

import torch
import numpy as np
import cv2
import torchvision
from PIL import Image
import matplotlib.pyplot as plt
import pycocotools.mask as mask_util
from omegaconf import OmegaConf
import torchvision.transforms.v2 as transforms
from torchvision.transforms.functional import InterpolationMode

from lavis.common.registry import registry
from lavis.processors.blip_processors import BlipImageBaseProcessor

import random
@registry.register_processor("dynrefer")
class DynReferProcessor(BlipImageBaseProcessor):
    # 初始化 DynReferProcessor 对象，并设置图像处理参数，如图像大小、均值和标准差。如果均值和标准差未定义，则使用默认值。
    def __init__(                                      # 控制图像缩放范围
            self, image_size=364, mean=None, std=None, min_scale=0.5, max_scale=1.0
    ):
        super().__init__(mean=mean, std=std)
        if mean is None:
            mean = (0.48145466, 0.4578275, 0.40821073)
        if std is None:
            std = (0.26862954, 0.26130258, 0.27577711)

        # 定义对图像区域的变换操作，使用双三次插值调整图像大小，并标准化图像数据
        region_transform = [
            # 将图像大小调整为 (image_size, image_size)，使用双三次插值（BICUBIC）来放大或缩小图像。
                transforms.Resize(
                    (image_size, image_size), interpolation=InterpolationMode.BICUBIC
                ),
                transforms.ToImage(),
                # transforms.ToImageTensor(),
                # 将图像的数据类型转换为特定的格式
                transforms.ConvertImageDtype(),
                # 对图像进行标准化，将每个像素值减去均值 mean 并除以标准差 std。这一步骤用于将图像的像素值调整到统一的范围，有助于加快模型收敛速度并提高稳定性。
                transforms.Normalize(mean, std),
            ]

        # 将这些变换组合在一起，形成最终的图像处理流水线。
        self.transform = transforms.Compose(
            region_transform
        )

        expand_ratio = 8 # 用于定义全局视图的缩放比率
        # 定义了全局图像的处理操作，生成比区域视图更大的全局视图
        global_transform = [
                transforms.Resize(
                    (image_size * expand_ratio, image_size * expand_ratio), interpolation=InterpolationMode.BICUBIC
                ),
                transforms.ToImage(),
                transforms.ConvertImageDtype(),
                transforms.Normalize(mean, std),
            ]

        # 将全局图像的变换操作组合成一个流水线。
        self.global_transform = transforms.Compose(
            global_transform
        )

        # if False, transform the arbitrary mask into bbox
        self.with_seg = True # 表示是否使用分割掩码，如果为 False，则将掩码转换为边界框。
        self.num_views = 2 # 表示生成的视图数量，默认为 2。

    # 该函数接收图像和分割信息 segs，并将分割掩码转换为边界框 bboxes 和掩码 masks。
    # 根据 segs 的不同类型，生成对应的掩码（分割掩码或边界框掩码）。
    def seq2mask(self, image, segs):
        w, h = image.size
        bboxes = []
        masks = []
        for seg in segs:
            if isinstance(seg, list):
                seq = []
                for seg_ in seg:
                    seq.extend(seg_)
                x1, y1 = np.array(seq).reshape(-1, 2).min(0)
                x2, y2 = np.array(seq).reshape(-1, 2).max(0)
                if x1 >= x2-1 and x2 - 0 > 0:
                    x1 = x2 - 1
                elif x1 >= x2-1 and w - x1 > 0:
                    x2 = x1 + 1
                if y1 >= y2-1 and y2 - 0 > 0:
                    y1 = y2 -1
                elif y1 >= y2-1 and h - y1 > 0:
                    y2 = y1 + 1
                bbox = [x1, y1, x2, y2]
                mask = np.zeros((h, w), np.uint8)
                for seg_ in seg:
                    mask = cv2.fillPoly(mask, np.array(seg_).reshape(1, -1, 2).astype(np.int64), 1)
                bboxes.append(bbox)
                masks.append(mask)
            else:
                if isinstance(seg["counts"], list):
                    seg = mask_util.frPyObjects(seg, *seg["size"])
                elif not isinstance(seg["counts"], bytes):
                    seg["counts"] = seg["counts"].encode()
                mask = mask_util.decode(seg)
                x1, x2 = np.nonzero(mask.sum(0) != 0)[0][0], np.nonzero(mask.sum(0) != 0)[0][-1]
                y1, y2 = np.nonzero(mask.sum(1) != 0)[0][0], np.nonzero(mask.sum(1) != 0)[0][-1]
                bbox = [x1, y1, x2, y2]
                bboxes.append(bbox)
                masks.append(mask)

        if not self.with_seg:
            masks = []
            for bbox in bboxes:
                x1, y1, x2, y2 = bbox
                seg = [[x1, y1, x1, y2, x2, y2, x2, y1]]
                mask = np.zeros((h, w), np.uint8)
                for seg_ in seg:
                    mask = cv2.fillPoly(mask, np.array(seg_).reshape(1, -1, 2).astype(np.int64), 1)
                masks.append(mask)
        return np.array(bboxes), masks

    # 该函数处理图像的多个层级区域，基于级联的边界框生成区域图像和边界框。
    # 对每个边界框进行裁剪，并调整其位置坐标，最后将处理好的图像和边界框组合返回。
    def cascade_region_process(self, image, cascade_bboxes):
        w, h = image.size
        cascade_bboxes = torch.from_numpy(cascade_bboxes)
        cascade_bboxes[..., 0] = cascade_bboxes[..., 0].clip(min=0, max=w)
        cascade_bboxes[..., 1] = cascade_bboxes[..., 1].clip(min=0, max=h)
        cascade_bboxes[..., 2] = cascade_bboxes[..., 2].clip(min=0, max=w)
        cascade_bboxes[..., 3] = cascade_bboxes[..., 3].clip(min=0, max=h)
        cascade_bboxes = cascade_bboxes.to(torch.int64)
        target_bboxes = cascade_bboxes[0]

        cascade_region_images = []
        cascade_region_bboxes = []

        for bboxes in cascade_bboxes:
            region_images = []
            region_bboxes = []
            for bbox, target_bbox in zip(bboxes, target_bboxes):
                x1, y1, x2, y2 = bbox
                region_image = Image.fromarray(np.array(image)[y1:y2, x1:x2])
                wr, hr = region_image.size
                region_bbox = copy.deepcopy(target_bbox)
                bias = torch.LongTensor([x1, y1, x1, y1])
                region_bbox = region_bbox - bias

                target = {"boxes": torchvision.tv_tensors.BoundingBoxes(region_bbox[None], format="XYXY", canvas_size=(hr, wr))}
                region_image, target = self.transform(region_image, target)
                region_bbox = target["boxes"].data.to(torch.float32)

                region_images.append(region_image)
                region_bboxes.append(region_bbox[0])
            cascade_region_images.append(torch.stack(region_images, 0))
            cascade_region_bboxes.append(torch.stack(region_bboxes, 0))

        return torch.stack(cascade_region_images, 0), torch.stack(cascade_region_bboxes, 0)
    
    # 根据原始边界框 org_bboxes，为图像选择多个视图，包括基本视图和候选视图。
    # 使用 phash 函数计算图像区域的哈希值，确保候选视图具有显著差异。
    # 通过随机选择或贪婪搜索算法从候选视图中选择最适合的视图。
    def select_regions(self, image, org_bboxes):
        image_arr = np.array(image)
        image_arr = cv2.cvtColor(image_arr, cv2.COLOR_RGB2GRAY)
        image_arr = image_arr.astype(np.float32)
        num_views = self.num_views

        # one basic view
        # 定义基本视图的权重，0 表示不对边界框进行缩放。
        weights = [0]
        w, h = image.size
        oowh = np.array([0, 0, w, h]).astype(np.float32)
        basic_bboxes = []
        basic_phash_codes = []
        for i in range(len(weights)):
            bboxes, phash_codes = [], []
            for bbox in org_bboxes:
                bbox_arr = np.array(bbox).astype(np.float32)
                temp = bbox_arr + (oowh - bbox_arr) * weights[i]
                bboxes.append(temp)
                phash_codes.append(self.phash(image_arr, temp))
            basic_bboxes.append(bboxes)
            basic_phash_codes.append(phash_codes)
        basic_bboxes = np.array(basic_bboxes)
        basic_ratios = np.zeros(basic_bboxes.shape[:2])

        # candidate views
        if self.num_views > 1:
            num_candidate_views = 10
            # 生成候选视图的缩放权重，从 1/10 到 10/10
            weights = [((i+1)/(num_candidate_views)) for i in range(num_candidate_views)]
            selected_bboxes = []
            selected_ratios = []
            for i, bbox in enumerate(org_bboxes):
                bbox_arr = np.array(bbox).astype(np.float32)
                candidate_phash_codes = []
                candi_bboxes = []
                for w in weights:
                    candi_bbox = bbox_arr + (oowh - bbox_arr) * w
                    candi_bboxes.append(candi_bbox)
                    candidate_phash_codes.append(self.phash(image_arr, candi_bbox))
                candidate_phash_codes = np.stack(candidate_phash_codes) 

                # if self.split == "train":
                #     # random selection
                #     possible_numbers = list(range(0, num_candidate_views))
                #     # 随机选择 num_views-1 个候选视图。
                #     unique_random_integers = np.array(random.sample(possible_numbers, self.num_views-1))
                #     selected_bbox = np.array(candi_bboxes)[unique_random_integers]
                #     selected_ratio = np.array(weights)[unique_random_integers]
                if self.split == "train":
                    # random selection
                    possible_numbers = list(range(0, num_candidate_views - 1))  # 排除缩放权重为 1 的候选视图
                    # 随机选择 num_views-2 个候选视图
                    unique_random_integers = np.array(random.sample(possible_numbers, self.num_views - 2))
                    # 添加最后一个视图（缩放权重为 1）
                    unique_random_integers = np.append(unique_random_integers, num_candidate_views - 1)
                    # 根据选择的索引获取候选边界框和缩放权重
                    selected_bbox = np.array(candi_bboxes)[unique_random_integers]
                    selected_ratio = np.array(weights)[unique_random_integers]

                # 在非训练模式（如验证或测试模式）下，候选视图是通过贪婪搜索的方式生成的。
                # 使用感知哈希值（phash）计算候选视图与基本视图之间的差异，选择差异最大的视图。
                # 这种方法确保在推理阶段选择的视图具有显著的视觉差异，便于模型更好地理解
                else:
                    # greedy search
                    difference = np.zeros(num_candidate_views)
                    difference += (((basic_phash_codes[0][i][None] ^ candidate_phash_codes).sum(-1))) / ((np.array(weights)))
                    selected_ind = []
                    selected_bbox = []
                    selected_ratio = []
                    
                # 贪婪选择 num_views-2 个视图
                    for _ in range(self.num_views - 2):
                        ind = difference.argmax()
                        selected_ind.append(ind)
                        selected_ratio.append(weights[ind])
                        selected_bbox.append(candi_bboxes[ind])
                        difference[np.array(selected_ind).astype(np.int64)] = 0

                    # 强制将最后一个视图设置为缩放权重为 1
                    selected_ind.append(num_candidate_views - 1)
                    selected_ratio.append(weights[-1])  # weights[-1] 对应缩放权重为 1
                    selected_bbox.append(candi_bboxes[-1])  # candi_bboxes[-1] 对应缩放权重为 1 的边界框

                    selected_bbox = np.array(selected_bbox)

                selected_bboxes.append(selected_bbox)
                selected_ratios.append(selected_ratio)
            cascade_bboxes = np.concatenate([basic_bboxes[0:1], np.array(selected_bboxes).transpose(1, 0, 2)], 0)
            cascade_ratios = np.concatenate([basic_ratios[0:1], np.array(selected_ratios).transpose(1, 0)], 0)
            # print("cascade_ratios的值",cascade_ratios)
        else:
            cascade_bboxes = basic_bboxes
            cascade_ratios = basic_ratios
        return cascade_bboxes, cascade_ratios
    
    # 感知哈希函数，接收图像区域并通过离散余弦变换（DCT）生成区域的哈希值，用于判断图像的视觉相似性。
    # 生成的哈希值是一个二进制数组，表示图像区域的特征。
    def phash(self, image_arr, bbox, res=224, epsilon=1e-8):
        x1, y1, x2, y2 = bbox.astype(np.int64)
        region_arr = cv2.resize(image_arr[y1:y2, x1:x2], (res, res))
        region_arr = cv2.dct(region_arr)
        region_arr=region_arr[0:8,0:8]
        bar = region_arr.mean()
        hash_value = np.array([1 if pixel > bar else 0 for pixel in region_arr.ravel()], dtype=np.int8)
        return hash_value
    
    # 调用 seq2mask、select_regions 和 cascade_region_process 来生成最终的输出图像数据和边界框信息。
    def __call__(self, image, segs, cascade_bboxes=None):
        bboxes, _ = self.seq2mask(image, segs)
        cascade_bboxes, cascade_ratios = self.select_regions(image, bboxes)
        cascade_region_images, cascade_region_bboxes  = self.cascade_region_process(image, cascade_bboxes)

        output = {"cascade_region_images": cascade_region_images.permute(1, 0, 2, 3, 4),
                  "cascade_region_bboxes": cascade_region_bboxes.permute(1, 0, 2),
                  "cascade_region_ratios": torch.from_numpy(cascade_ratios).permute(1, 0),
                  }

        return output

    # 用于根据配置文件创建类的实例
    @classmethod
    def from_config(cls, cfg=None):
        if cfg is None:
            cfg = OmegaConf.create()

        image_size = cfg.get("image_size", 364)

        mean = cfg.get("mean", None)
        std = cfg.get("std", None)

        min_scale = cfg.get("min_scale", 0.5)
        max_scale = cfg.get("max_scale", 1.0)

        return cls(
            image_size=image_size,
            mean=mean,
            std=std,
            min_scale=min_scale,
            max_scale=max_scale,
        )


   