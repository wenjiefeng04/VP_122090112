import os
import torch
import sys
import re
# not showing print message in terminal because it's redirected due to multiple prcosses
import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    stream=sys.stdout
)
# # must be before import vllm
# os.environ['VLLM_USE_V1'] = '0'

# not inside vllm package
vllm_path = os.path.join(os.path.dirname(__file__), 'vllm')
sys.path.insert(0, vllm_path) #add vllm to path from top

from vllm import LLM, SamplingParams
from transformers import Qwen3OmniMoeProcessor
from qwen_omni_utils import process_mm_info

import os
import json
import argparse
import logging
from langchain_core.output_parsers import PydanticOutputParser

from generation_template_CN import GenerationModel

def is_json_serializable(obj):
    try:
        json.dumps(obj)
        return True
    except (TypeError, OverflowError):
        return False

def build_input(processor, messages, use_audio_in_video):
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    audios, images, videos = process_mm_info(messages, use_audio_in_video=use_audio_in_video)

    inputs = {
        'prompt': text,
        'multi_modal_data': {},
        "mm_processor_kwargs": {
            "use_audio_in_video": use_audio_in_video,
        },
    }

    if images is not None:
        inputs['multi_modal_data']['image'] = images
    if videos is not None:
        inputs['multi_modal_data']['video'] = videos
    if audios is not None:
        inputs['multi_modal_data']['audio'] = audios
    
    return inputs

def seperate_output(full_output):
    '''Seperate the model output into the thinking part and the json part.'''
    if '<think>' in full_output and '</think>' in full_output:
        thinking_match = re.search(r'<think>(.*?)</think>', full_output, re.DOTALL)
        json_match = re.search(r'(\{.*\})', full_output, re.DOTALL)
        
        if thinking_match and json_match:
            thinking = thinking_match.group(1).strip()
            # json_data = json.loads(json_match.group(1))
            json_data = json_match.group(1) # is seriable only check string format
            return thinking, json_data
    
    logging.info("Could not find thinking or JSON part in the output.")
    # in this case, the whole output is treated as thinking
    return full_output, "\{\}"

def aggressive_json_fix(json_str):
    """更激进的 JSON 修复"""
    # 移除可能的问题字符
    json_str = re.sub(r'[\u201c\u201d]', '"', json_str)  # 中文引号
    json_str = re.sub(r'\n', ' ', json_str)  # 移除换行
    json_str = re.sub(r'\t', ' ', json_str)  # 移除制表符
    
    # 手动修复明显的双引号问题
    json_str = re.sub(r'(".*?)"(.*?")', r'\1\\"\2', json_str)
    
    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        # 最后尝试：提取最可能的部分
        match = re.search(r'\{.*\}', json_str, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
        raise

def safe_json_parse(json_str):
    """安全解析 JSON，自动修复常见问题"""
    
    # 修复1: 转义字符串中的双引号
    def escape_quotes_in_strings(match):
        content = match.group(1)
        # 转义内容中的双引号，但保留已经转义的双引号
        content = content.replace('"', '\\"')
        content = content.replace('\\\\"', '\\"')  # 修复过度转义
        return f'"{content}"'
    
    # 修复字符串值中的双引号
    json_str = re.sub(r'"([^"]*)"', escape_quotes_in_strings, json_str)
    
    # 修复2: 处理中文引号
    json_str = re.sub(r'[“”]', '"', json_str)
    
    try:
        return json.loads(json_str)
    except json.JSONDecodeError as e:
        print(f"JSON 解析错误: {e}")
        # 如果还是失败，尝试更激进的修复
        return aggressive_json_fix(json_str)
    

# Instruct the model to sperate output in thinking and json part. And the thinking must be in tags.
format_instruction = '''格式说明：首先，在 <think> 和 </think> 标签之间写下你的完整思考过程，包括：对输入内容的理解和分析，提取关键信息的过程，构建认知模型的推理逻辑，任何不确定的地方或需要假设的内容。然后，在思考过程之后，输出一个完整的 JSON 对象，输出格式应为符合以下 JSON 模式的 JSON 实例。\n\n例如，对于模式{"properties": {"foo": {"title": "Foo", "description": "a list of strings", "type": "array", "items": {"type": "string"}}}, "required": ["foo"]} 对象{"foo": ["bar", "baz"]}是该模式的格式正确的实例。对象{"properties": {"foo": ["bar", "baz"]}}的格式不正确。\n\n以下是输出模式：\n\n{"$defs": {"CognitiveModel": {"properties": {"situation": {"description": "触发思考过程或情绪反应的情境或特定事件。例如：“考虑账单”、“想请儿子帮忙修改简历”、“被老板批评的记忆”。", "title": "Situation", "type": "string"}, "automatic_thoughts": {"description": "这些是针对特定情境自发产生的想法，通常不受意识控制。例如：“如果我没钱了怎么办？”、“我应该能自己做这件事。”、“我应该更努力一些。”。", "title": "Automatic Thoughts", "type": "string"}, "emotion": {"description": "对这些自动思维产生的感受或情绪。你必须从以下情绪中选择最多三种：`悲伤/沮丧/孤独/不快乐`、`焦虑/担忧/恐惧/害怕/紧张`、`愤怒/生气/恼怒/烦躁`、`羞愧/屈辱/尴尬`、`失望`、`嫉妒/羡慕`、`内疚`、`受伤`、`怀疑`。", "title": "Emotion", "type": "string"}, "behavior": {"description": "情绪和想法引发的行为或动作。例如：“继续坐在沙发上，反复思考自己的失败”、“回避向儿子求助”、“反复思考自己是多么失败”。", "title": "Behavior", "type": "string"}}, "required": ["situation", "automatic_thoughts", "emotion", "behavior"], "title": "CognitiveModel", "type": "object"}}, "properties": {"life_history": {"description": "此字段旨在记录有关患者的重要背景信息，例如可能导致其当前精神状态或行为的重大生活事件或情况。", "title": "Life History", "type": "string"}, "core_beliefs": {"description": "核心信念是指一个人对自身、他人或世界所持有的根本性、根深蒂固的信念。这些信念通常是个人身份认同和世界观的核心，在认知行为疗法（CBT）中，它们被认为会影响人们如何解读自身经历。您必须从以下三个类别中至少选择一个核心信念：“无助信念”、“不被爱信念”和“无价值信念”。", "title": "Core Beliefs", "type": "string"}, "core_belief_description": {"description": "鉴于你选择的核心信念，请从所选的核心信念类别中选择一个或多个描述：如果是无助的信念，请从“我无助”、“我无能”、“我无能为力、软弱、脆弱”、“我是一个受害者”、“我需要帮助”、“我被困住了”、“我失控了”、“我是一个失败者、一个废物”、“我有缺陷”中至少选择一个。如果是不可爱的信念，请从“我不可爱”、“我没有吸引力”、“我不受欢迎、不受欢迎”、“我注定会被拒绝”、“我注定会被抛弃”、“我注定会孤独”中至少选择一个。如果是毫无价值的信念，请从“我毫无价值、是个废物”、“我不道德”、“我很坏——危险、有毒、邪恶”、“我不配活下去”中至少选择一个。", "title": "Core Belief Description", "type": "string"}, "intermediate_beliefs": {"description": "这些信念虽然不如核心信念那样根深蒂固，但仍然在一个人如何理解世界和与世界互动方面发挥着重要作用。它们通常以态度、规则和假设的形式出现。", "title": "Intermediate Beliefs", "type": "string"}, "intermediate_beliefs_during_depression": {"description": "该字段指的是在抑郁发作期间特别活跃或突出的中间信念。其目的是了解这些信念如何在抑郁发作期间改变或影响个体的思维和行为。", "title": "Intermediate Beliefs During Depression", "type": "string"}, "coping_strategies": {"description": "应对策略是指一个人用来处理压力或负面情绪的方法。这既包括健康的策略（例如运动、寻求社会支持），也包括不健康的策略（例如药物滥用、逃避）。", "title": "Coping Strategies", "type": "string"}, "cognitive_models": {"description": "你必须根据要求提供至少 3 个不同的认知模型。", "items": {"$ref": "#/$defs/CognitiveModel"}, "title": "Cognitive Models", "type": "array"}}, "required": ["life_history", "core_beliefs", "core_belief_description", "intermediate_beliefs", "intermediate_beliefs_during_depression", "coping_strategies", "cognitive_models"]}'''

if __name__ == '__main__':
    # vLLM engine v1 not supported yet
    # os.environ['VLLM_USE_V1'] = '0'

    # MODEL_PATH = "/122090112/Model/Qwen/Qwen3-Omni-30B-A3B-Instruct"
    MODEL_PATH = "/122090112/Model/Qwen/Qwen3-Omni-30B-A3B-Thinking"

    llm = LLM(
            model=MODEL_PATH, trust_remote_code=True, gpu_memory_utilization=0.95,
            tensor_parallel_size=torch.cuda.device_count(),
            limit_mm_per_prompt={'image': 3, 'video': 3, 'audio': 3},
            max_num_seqs=8, # allow batch size 8
            max_model_len=32768,
            seed=1234,
    )

    sampling_params = SamplingParams(
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        max_tokens=16384,
    )

    processor = Qwen3OmniMoeProcessor.from_pretrained(MODEL_PATH)
    USE_AUDIO_IN_VIDEO = True
    
    cnt = 0
    missing = []
    json_list = []
    # Start processing data: 100 patients, i.e. 100 transcripts
    for transcript in sorted(os.listdir('/122090112/Dataset/PDCH/extracted/transcript')):
        # if cnt > 0:
        #     logging.info(f"Processed {cnt} transcripts. Stopping for demo.")
        #     break
        with open(os.path.join('/122090112/Dataset/PDCH/extracted/transcript', transcript), 'r', encoding='utf-8') as f:
            text = f.read()
        query = "根据治疗记录，按照以下说明的格式总结患者的个人病史。\n\n{text}".format(text=text)
        pydantic_parser = PydanticOutputParser(pydantic_object=GenerationModel.CognitiveConceptualizationDiagram)
        # logging.info("\n\nThe format instruction:",pydantic_parser.get_format_instructions())
    
        message = [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "你是一位专业且富有同理心的中国认知行为治疗师(CBT therapist)。你刚刚结束了一次与患者的治疗。你的目标是根据你们的谈话内容，重建患者的认知模型。"},
                ]
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "{query}\n\n格式说明：\n{format_instructions}你应该遵循认知行为疗法的理念，并通过治疗过程找出患者的认知行为模型。.".format(query=text, format_instructions=format_instruction)},
                ]
            }
        ]
        inputs = [build_input(processor, message, use_audio_in_video=USE_AUDIO_IN_VIDEO)]
        outputs = llm.generate(inputs, sampling_params=sampling_params)
        # result = [outputs[i].outputs[0].text for i in range(len(outputs))]
        result = outputs[0].outputs[0].text
        logging.info("Raw output:", result)
        
        thinking, json_file = seperate_output(result)
        if json_file == "\{\}":
            logging.info(f"Skipping {transcript} due to missing JSON part.")
            missing.append(transcript)
            # continue
        
        try: 
            format_json = pydantic_parser.parse(json_file).model_dump()
        except Exception as e:
            print(f"解析失败，尝试修复 JSON: {e}")
            fixed_json = safe_json_parse(json_file)
            try:
                format_json = pydantic_parser.parse(fixed_json).model_dump()
                print("✅ 修复后解析成功")
            except Exception as e2:
                print(f"修复后仍然失败: {e2}")
                format_json = {"error": str(e2), "raw_data": json_file}
                missing.append(transcript)
                
        if is_json_serializable(format_json):
            format_json["thinking"] = thinking
            format_json["name"] = transcript.replace('_transcript.txt','')
            json_list.append(format_json)
            logging.info(f"Successfully processed and saved result for {transcript}.")
        else:
            logging.info(f"Result for {transcript} is not JSON serializable.")
            
        
        cnt += 1
        
    logging.info(f"Processing completed. Total processed: {cnt}. Missing JSON in {len(missing)} transcripts: {missing}")
    
    with open("/122090112/Extracted_CM.json", 'w', encoding='utf-8') as f:
        json.dump(json_list, f, ensure_ascii=False, indent=4)