
import logging
import os
import cv2
import copy
import random
import numpy as np
import torch
from PIL import Image
import pycocotools.mask as mask_util
from pycocotools.coco import COCO
import matplotlib.pyplot as plt

from lavis.datasets.datasets.base_dataset import BaseDataset

class DynReferDataset(BaseDataset):
    def __init__(self,
                 vis_processor,
                 text_processor,
                 split,
                 **kwargs):
        self.split = split #保存传入的数据集分割方式（训练集、验证集等）
        self.with_seg = kwargs.get("with_seg", False)
        self.obj_lvl = kwargs.get("obj_lvl", True)
        self.max_imgs = int(kwargs.get("max_imgs", int(1e7)))
        self.max_objs = int(kwargs.get("max_objs", int(1e7)))
        self.ann_files = kwargs.get("annotations", None)
        tag_list = kwargs.get("tag_list", "dynrefer/common/tagging/ram_tag_list.txt")
        with open(tag_list, "r") as fr: # 打开标签文件并读取所有标签行。
            self.tag_list = fr.readlines()
        self.tag_list = [tag.strip() for tag in self.tag_list]
        self.num_tags = len(self.tag_list)

        ann_files = self.ann_files[split] # 根据分割方式（训练集或验证集）获取相应的注释文件
        if self.split == "train":
            self.format_ann_files_train(ann_files)
        else:
            self.format_ann_files_eval(ann_files)

        self.vis_processor = vis_processor
        self.text_processor = text_processor
        if self.vis_processor is not None:
            self.vis_processor.with_seg = self.with_seg
            self.vis_processor.num_views = kwargs.get("num_views", 2)
            self.vis_processor.split = self.split


    def format_ann_files_train(self, ann_files):
        self.annotation = []
        for ann_file in ann_files:
            file = COCO(ann_file)
            self.dataset_info = file.dataset.get("dataset", dict()) # 获取数据集的元数据信息，如果不存在则返回一个空字典。
            # img包含image中的id，file_name，h，w，extr。
            for img in list(file.imgs.values())[:self.max_imgs]:
                ann = dict()
                ann.update(self.dataset_info) # 将数据集元数据添加到注释字典中。
                ann.update(img) # 将图像的具体信息（如图像 ID、宽高等）添加到注释字典中。
                objs = file.imgToAnns[img["id"]] # 获取与该图像相关联的所有对象注释。
                train_objs = []
                # 处理每个对象的注释
                for obj in objs:
                    # 遍历当前图像的每个对象注释 obj，提取其中的 extra_info 字段。
                    parser_result = obj["extra_info"].get("parser_result", dict())
                    # parser_result.pop("graph")
                    new_extra_info = {"parser_result": parser_result} # 创建一个新的 extra_info 字典，只保留 parser_result，移除其他多余信息
                    obj.pop("extra_info")
                    obj["extra_info"] = new_extra_info
                    train_objs.append(obj)
                if len(train_objs) == 0:
                    continue
                if self.obj_lvl:
                    for train_obj in train_objs:
                        obj_ann = copy.deepcopy(ann) # 深拷贝当前图像的注释信息，避免修改原始数据。
                        obj_ann["objs"] = [train_obj]
                        self.annotation.append(obj_ann)
                else:
                    ann["objs"] = train_objs
                    self.annotation.append(ann) # 将处理好的图像注释添加到总注释列表中。

    def format_ann_files_eval(self, ann_files):
        try:
            assert len(ann_files)==1
        except:
            self.annotation = []
            self.dataset_info = dict()
            return
        ann_file = ann_files[0]
        self.annotation = []
        file = COCO(ann_file)
        self.dataset_info = file.dataset.get("dataset", dict())
        for img in list(file.imgs.values())[:self.max_imgs]:
            ann = dict()
            ann.update(self.dataset_info)
            ann.update(img)
            objs = file.imgToAnns[img["id"]]
            eval_objs = []
            for obj in objs:
                eval_objs.append(obj)
            ann["objs"] = eval_objs
            self.annotation.append(ann)

    def visualize(self, ann):
        image_root = ann["image_root"] # 从注释字典 ann 中获取图像的根路径。
        img_path = os.path.join(image_root, ann["file_name"]) # 拼接图像根路径和文件名，得到图像的完整路径。
        print("img_path",img_path)
        image = cv2.imread(img_path)
        h, w, _ = image.shape
        expand_ratio = 5 # 设置图像放大的比例
        captions_to_draw = [] # 初始化一个空列表，用于存储每个对象的文字说明及其在图像上的位置。
        captions = []
        # 遍历注释字典 ann 中的所有对象，每个对象 obj 包含该对象的详细信息。
        for obj in ann["objs"]:
            caption = obj["caption"] # 获取对象的文字描述 caption。
            seg = obj["segmentation"] # 获取对象的分割掩码信息 seg。

            # 处理分割掩码（列表或 RLE 格式）
            if isinstance(seg, list):
                mask = np.zeros((h, w), np.uint8)
                for seg_ in seg:
                    mask = cv2.fillPoly(mask, np.array(seg_).reshape(1, -1, 2).astype(np.int64), 1)
            else:
                mask = mask_util.frPyObjects(seg, *seg["size"])
                mask = mask_util.decode(mask)
            
            # 计算文字说明的显示位置，并按 expand_ratio 进行放大。
            pos = (np.array(np.nonzero(mask)).min(1).astype(np.int64)[1] * expand_ratio,
                   np.array(np.nonzero(mask)).mean(1).astype(np.int64)[0] * expand_ratio)

            # 将分割掩码应用到图像
            mask = mask.astype(np.bool_)
            mask_3d_color = np.zeros((h, w, 3), dtype="uint8")
            rgb = np.random.randint(0, 255, (1, 3), dtype=np.uint8)
            mask_3d_color[mask] = rgb
            image[mask] = image[mask] * 0.5 + mask_3d_color[mask] * 0.5

            # 将当前对象的文字说明 caption 和对应的位置 pos 保存到 captions_to_draw 列表中，以便稍后绘制。
            captions_to_draw.append((caption, pos))

        # 放大图像
        dsize = (w * expand_ratio, h * expand_ratio)
        image = cv2.resize(image, dsize)

        # 绘制文字说明
        for caption, pos in captions_to_draw:
            cv2.putText(image, caption, pos, cv2.FONT_HERSHEY_SIMPLEX, fontScale=3, color=(255, 255, 255),
                            thickness=2)

        return image

    # 根据给定的注释 ann，获取其中的对象列表 objs，并根据训练或验证模式对对象进行筛选。
    def get_objs(self, ann):
        objs = ann["objs"]
        if self.split == "train":
            # to avoid oom
            if len(objs) > self.max_objs:
                selects = np.arange(0, len(objs))
                np.random.shuffle(selects)
                selects = selects[:self.max_objs]
                objs = [objs[idx] for idx in selects]
        return objs

    # 从给定的注释和对象中提取图像路径，加载图像，并调用视觉处理器进行处理。
    def get_vision_data(self, ann, objs):
        image_path = os.path.join(ann["image_root"], ann["file_name"])
        # print("image_path",image_path)
        image = Image.open(image_path).convert("RGB")
        # segs=[ [[312, 279, 312, 330, 361, 330, 361, 279]],  # 对象1的分割信息
              #  [[100, 150, 200, 300]]  # 对象2的分割信息]
        segs = [obj["segmentation"] for obj in objs]
        data = self.vis_processor(image, segs)
        return data

    # 这个函数用于可视化处理后的视觉数据，特别是对分割区域进行标注。（后面没用到）
    def visualize_vision_data(self, vision_data):
        region_images = vision_data["cascade_region_images"][0]
        region_bboxes = vision_data["cascade_region_bboxes"][0]
        for region_image, region_bbox in zip(region_images, region_bboxes):
            mean = torch.Tensor(self.vis_processor.normalize.mean)
            std = torch.Tensor(self.vis_processor.normalize.std)
            region_image = region_image.permute(1, 2, 0)
            x1, y1 ,x2, y2 = region_bbox.to(torch.int64)

            h, w, _ = region_image.shape
            region_image = ((region_image * std + mean) * 255).to(torch.float64)

            mask_3d_color = np.zeros((h, w, 3), dtype="uint8")
            mask = np.zeros((h, w))
            mask[y1:y2, x1:x2] = 1
            mask = mask.astype(np.bool_)
            mask_3d_color[mask] = np.array([[0, 255, 0]], dtype=np.uint8)
            region_image[mask] = region_image[mask] * 0.5 + mask_3d_color[mask] * 0.5
            region_image = region_image.to(torch.uint8)

            plt.imshow(region_image)
            plt.show()
            plt.pause(5) 
            plt.savefig("output.png")

        return

    # 从注释和对象中提取文字说明，并生成相应的标签数据和合成的文字描述。
    def get_language_data(self, ann, objs):
        if self.split == "train":
            caps = [obj["caption"] for obj in objs] # 提取每个对象的文字说明
            global_cap = [obj["global_cap"] for obj in objs]
            # caps = [f"{obj.get('caption', '')} {global_cap}".strip() for obj in objs]


            # tags：是一个张量（tensor），用于存储每个对象的标签信息
            # len(objs)表示对象的数量，即图像中有多少个带有文字说明的对象
            # num_tags * 2 表示标签的双倍长度，将标签分成两部分来存储不同的标签集
            tags = torch.zeros([len(objs), self.num_tags * 2])
            synth_caps = []
            # 处理训练模式中的额外  信息
            # 遍历每个对象的额外信息，提取其中的标签集 tag_set1 和 tag_set2，并更新标签张量 tags。
            # 提取合成的文字说明 pred_result，并保存到 synth_caps 列表中。
            for i, obj in enumerate(objs):
                extra_info = obj["extra_info"]
                if "tag_set1" in extra_info.get("parser_result", dict()):
                    tag_set1 = extra_info["parser_result"].get("tag_set1", [])
                    # 对于 tag_set1 中的每个标签 j，代码将 tags[i, j] 位置的值设为 1，表示对象 i 包含标签 j
                    # tags[51,2051]表示第51个对象 在2052位置上有标签
                    for j in tag_set1:
                        tags[i, j] = 1
                if "tag_set2" in extra_info.get("parser_result", dict()):
                    tag_set2 = extra_info["parser_result"].get("tag_set2", [])
                    for j in tag_set2:
                        tags[i, j + self.num_tags] = 1
                if "pred_result" in extra_info:
                    synth_cap = extra_info["pred_result"].get("caption", "")
                    if isinstance(synth_cap, list):
                        synth_cap = random.choice(synth_cap)
                    synth_caps.append(synth_cap)

        else:
            caps = [obj["caption"] for obj in objs]
            global_cap = [obj["global_cap"] for obj in objs]
            tags = torch.zeros([len(objs), self.num_tags * 2])
            synth_caps = [""] * len(caps)

        caps = [self.text_processor(cap) for cap in caps]
        synth_caps = [self.text_processor(cap) for cap in synth_caps]

        return {"caps": caps, "tags": tags.to(torch.long), "synth_caps": synth_caps,"global_cap": global_cap}

    # 获取单个样本
    def __getitem__(self, index):
        try:
            ann = self.annotation[index] # 根据给定的索引 index，从注释列表 self.annotation 中获取当前样本的注释信息。
            objs = self.get_objs(ann) # 调用 get_objs 函数，从注释中提取对象信息，可能会对对象进行筛选（例如在训练集中过滤掉多余的对象）。
            vision_data = self.get_vision_data(ann, objs) # 调用 get_vision_data 函数，从注释和对象中获取视觉数据，包括图像和分割信息。
            language_data = self.get_language_data(ann, objs) # 调用 get_language_data 函数，从注释和对象中提取语言数据，包括文字说明、标签等。

            # 对视觉数据进行可视化
            # print("对视觉数据进行可视化")
            # self.visualize_vision_data(vision_data)
            # 这里假设global_cap在images的extra_info里
            # global_cap = ann.get("extra_info", {}).get("global_cap", "")
            # img_info = next(img for img in annotation_json["images"] if img["id"] == image_id)



            # logging.info("caps: %s", {len(language_data["caps"])}, language_data["caps"])
            return {
                "cascade_region_images": vision_data["cascade_region_images"], # 级联区域的图像信息。
                "cascade_region_bboxes": vision_data["cascade_region_bboxes"], # 级联区域的边界框信息。
                "cascade_region_ratios": vision_data["cascade_region_ratios"], # 级联区域的比例信息。
                "caps": language_data["caps"], # 对象的文字说明。
                "global_cap": language_data["global_cap"], # 对象的全局描述信息。
                # 对象的 extra_info 中提取的图形信息（可能是场景图或语义图）
                "graphs": [obj["extra_info"].get("parser_result", dict()).get("graph", dict()) for obj in objs],
                "tags": language_data["tags"], # 对象的标签数据。
                "ids": [obj["id"] for obj in objs]} # 对象的唯一标识符。
        except:
            # print(f"find an invalid sample [{str(ann)}]")
            return self.__getitem__(index + 1)
        # except Exception as e:
        #     print(f"find an invalid sample at index {index}: {e}")
        #     # 不要递归，直接抛出异常或返回 None
        #     raise e
            # 或者 return None

    # 批处理：用于将多个样本组合成批次数据，并返回拼接后的张量和列表，适合输入到模型进行训练或推理。
    def collater(self, samples):
        cascade_region_images_list = []
        cascade_region_bboxes_list = []
        cascade_region_ratios_list = []
        global_images_list = []
        global_bboxes_list = []
        caps_list = []
        global_caps_list = []
        graphs_list = []
        tags_list = []
        ids_list = []
        batch_idx_list = []

        # 遍历每个样本，将各个字段添加到对应的列表中
        for idx, sample in enumerate(samples):
            cascade_region_images_list.append(sample["cascade_region_images"])
            cascade_region_bboxes_list.append(sample["cascade_region_bboxes"])
            cascade_region_ratios_list.append(sample["cascade_region_ratios"])
            caps_list.extend(sample["caps"])
            global_caps_list.extend(sample["global_cap"]) 
            graphs_list.extend(sample["graphs"])
            tags_list.append(sample["tags"])
            ids_list.extend(sample["ids"])
            batch_idx_list.extend([idx] * sample["cascade_region_bboxes"].shape[-2])

        return {
            "cascade_region_images": torch.cat(cascade_region_images_list, dim=0),
            "cascade_region_bboxes": torch.cat(cascade_region_bboxes_list, dim=0),
            "cascade_region_ratios": torch.cat(cascade_region_ratios_list, dim=0),
            "caps": caps_list,
            "global_cap": global_caps_list,
            "graphs": graphs_list,
            "tags": torch.cat(tags_list, dim=0),
            "ids": ids_list,
            "batch_idx": torch.LongTensor(batch_idx_list),
        }