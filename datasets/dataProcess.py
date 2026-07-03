import os
import json
import cv2

def process_json_files(input_folder, output_file):
    """
    将输入的 JSON 文件中的字段提取出来并重构为目标 JSON 结构。
    :param input_folder: 输入 JSON 文件所在的文件夹路径
    :param output_file: 生成的输出 JSON 文件路径
    """
    image_root="/media/bdfs/WD_Black/MIMIC-CXR/MIMIC-CXR/files"
    dataset_info = {
         "dataset": {
            "description": "Chest ImaGenome Dataset",
            "image_root": image_root,  # 可根据实际情况调整
            "extra_info": {}
        },
        "images": [],
        "annotations": []
    }

    json_files = [f for f in os.listdir(input_folder) if f.endswith(".json")]
    total_files = len(json_files)

    print(f"开始处理 {total_files} 个 JSON 文件...")

    image_id_counter = 0
    annotation_id_counter = 1
    

    for idx, json_file in enumerate(json_files):
        json_path = os.path.join(input_folder, json_file)
        print(idx,json_path)
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)

             # 生成图像路径
            file_name='p'+str(data["patient_id"])[:2]+'/'+'p'+str(data["patient_id"])+'/'+'s'+str(data["study_id"])+'/'+data["image_id"]+'.jpg'
            img_path = os.path.join(image_root, file_name)
            image = cv2.imread(img_path)
            h, w, _ = image.shape

            # 提取 image 信息
            image = {
                "id": data["image_id"],
                "file_name":file_name,
                "height": h,
                "width": w,
                "extra_info": {}
            }
            dataset_info["images"].append(image)

            # 提取 attributes 信息并转换为 annotations
            attributes = data.get("attributes", [])
            objects = data.get("objects", [])
            object_bbox_map = {
                obj["object_id"]: [obj["original_x1"], obj["original_y1"], obj["original_x2"], obj["original_y2"]] for obj in objects
            }

            
            for attr in attributes:
                object_id = attr.get("object_id")
                bbox = object_bbox_map.get(object_id, [])  # 查找对应的 bbox
                # print("bbox",bbox)
                # 跳过没有 bbox 的 attributes
                if not bbox:
                    continue

                # 生成 segmentation
                x1, y1, x2, y2 = bbox
                seg = [[x1, y1, x1, y2, x2, y2, x2, y1]]

                # 生成 caption
                caption=convert_phrases_to_single_string(attr.get("phrases", []), sentence_tokenizer)
                
                # 创建 annotation
                annotation = {
                    "id": annotation_id_counter,
                    "image_id": data["image_id"],  # 映射到新的 image_id
                    "caption": caption,
                    "bbox":bbox,
                    "segmentation":seg,
                    "extra_info": {
                            "vg_result":{} ,
                            "parser_result": {
                                "graph":{}
                                }  
                        }
                }
                parsed_annotation=parse_tag_single_process(parse_graph_single_process(annotation))
                if isinstance(parsed_annotation, list):
                    dataset_info["annotations"].extend(parsed_annotation)  # 遍历并添加
                else:
                    dataset_info["annotations"].append(parsed_annotation)  # 添加单个字典
                # dataset_info["annotations"].append(parse_tag_single_process(parse_graph_single_process(annotation)))
                annotation_id_counter += 1
                
            # print("一个文件的信息：",dataset_info)     
            image_id_counter += 1

        except Exception as e:
            print(f"处理文件 {json_file} 时出错: {e}")

        if (idx + 1) % 100 == 0:
            print(f"已处理 {idx + 1}/{total_files} 个文件...")

    
    # 将结果写入目标文件
    with open(output_file, "w", encoding="utf-8") as out_file:
        json.dump(dataset_info, out_file, indent=4, ensure_ascii=False)

    print(f"处理完成！结果已保存到 {output_file}")


if __name__ == "__main__":
    # 输入文件夹和输出文件路径
    input_folder = "/media/ext_mm/yxy/DynRefer_Data/train"
    output_file = "/media/ext_mm/yxy/DynRefer_Data/train.json"

    if os.path.isdir(input_folder):
        process_json_files(input_folder, output_file)
    else:
        print("输入的 JSON 文件夹路径无效，请检查路径！")
