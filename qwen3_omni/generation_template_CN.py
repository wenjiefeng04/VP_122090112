# From: https://github.com/ruiyiw/patient-psi/blob/main/python/generation/generation_template.py
from typing import List
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate

'''
The context or specific event that triggers a thought process or emotional response. Examples: `Thinking about bills`, `Thinking of asking son for help in revising resume`, `Memory of being criticized by boss`

These are spontaneous thoughts that occur in response to a situation, often without conscious control. Examples: `What if I run out of money?`, `I should be able to do this on my own.`, `I should have tried harder.`

The feelings or emotions that arise in response to the automatic thoughts. You must pick at most three of the emotions in this set: `sad/down/lonely/unhappy`, `anxious/worried/fearful/scared/tense`, `angry/mad/irritated/annoyed`, `ashamed/humiliated/embarrassed`, `disappointed`, `jealous/envious`, `guilty`, `hurt`, `suspicious`.

The actions or behaviors that result from the emotions and thoughts. Examples: `Continues to sit on couch; ruminates about his failures`, `Avoids asking son for help`, `Ruminates about what a failure he was`.
'''
class CognitiveModel(BaseModel):
    situation: str = Field(
        ...,
        description="触发思考过程或情绪反应的情境或特定事件。例如：“考虑账单”、“想请儿子帮忙修改简历”、“被老板批评的记忆”。")

    automatic_thoughts: str = Field(
        ...,
        description="这些是针对特定情境自发产生的想法，通常不受意识控制。例如：“如果我没钱了怎么办？”、“我应该能自己做这件事。”、“我应该更努力一些。”。")
    
    emotion: str = Field(
        ...,
        description="对这些自动思维产生的感受或情绪。你必须从以下情绪中选择最多三种：`悲伤/沮丧/孤独/不快乐`、`焦虑/担忧/恐惧/害怕/紧张`、`愤怒/生气/恼怒/烦躁`、`羞愧/屈辱/尴尬`、`失望`、`嫉妒/羡慕`、`内疚`、`受伤`、`怀疑`。")
    
    behavior: str = Field(
        ...,
        description="情绪和想法引发的行为或动作。例如：“继续坐在沙发上，反复思考自己的失败”、“回避向儿子求助”、“反复思考自己是多么失败”。")



class GenerationModel:
    # Add Chinese to it
    '''
    You are a Chinese CBT therapist who is professional and empathetic. Now you just ended a therapy session with a patient. Your goal is to reconstruct the cognitive model of the patient based on your conversations.
    query \n\nFormat instructions:\n format_instructions. You should follow the concepts of cognitive behavioral therapy and figure out the cognitive behavioral model of the patient from a therapy session.
    '''
    prompt_template = ChatPromptTemplate.from_messages([
        ('system', '你是一位专业且富有同理心的中国认知行为治疗师(CBT therapist)。你刚刚结束了一次与患者的治疗。你的目标是根据你们的谈话内容，重建患者的认知模型。'),
        ('user', '{query}\n\n格式说明：\n{format_instructions}你应该遵循认知行为疗法的理念，并通过治疗过程找出患者的认知行为模型。')
    ])
    
    '''
    This field is intended to capture important background information about the patient, such as significant life events or circumstances that may have contributed to their current mental state or behavior.

    Core beliefs are fundamental, deeply held beliefs that a person has about themselves, others, or the world. These are often central to a person's identity and worldview, and in CBT, are considered to influence how they interpret experiences. You must choose at least one core belief category from the 3 buckets: `Helpless belief`, `Unlovable belief`, and `Worthless belief`

    Given the core belief you have choose, pick one or more of the descriptions from the selected core belief category: If it is Helpless belief, pick at least one from `I am helpless`, `I am incompetent`, `I am powerless, weak, vulnerable`, `I am a victim`, `I am needy`, `I am trapped`, `I am out of control`, I am a failure, a loser`, `I am defective`. If it is Unlovable belief, pick at least one from `I am unlovable`, `I am unattractive`, `I am undesired, unwanted`, `I am bound to be rejected`, `I am bound to be abandoned`, `I am bound to be alone`. If it is Worthless belief, pick at least one from `I am worthless, a waste`, `I am immoral`, `I am bad - dangerous, toxic, evil`, `I don't deserve to live`.

    These are beliefs that are not as deep-seated as core beliefs but still play a significant role in how a person interprets and interacts with the world. They often take the form of attitudes, rules, and assumptions.

    This field refers to the intermediate beliefs that are specifically active or prominent during periods of depression. It's aimed at understanding how these beliefs change or influence the person's thinking and behavior during depressive episodes.

    Coping strategies are the methods a person uses to deal with stress or difficult emotions. This could include both healthy strategies (like exercise, seeking social support) and unhealthy ones (like substance abuse, avoidance).

    You must provide at least 3 distinct cognitive models based on the instructions.
    '''
    class CognitiveConceptualizationDiagram(BaseModel):
        life_history: str = Field(
            ...,
            description="此字段旨在记录有关患者的重要背景信息，例如可能导致其当前精神状态或行为的重大生活事件或情况。")
        core_beliefs: str = Field(
            ...,
            description="核心信念是指一个人对自身、他人或世界所持有的根本性、根深蒂固的信念。这些信念通常是个人身份认同和世界观的核心，在认知行为疗法（CBT）中，它们被认为会影响人们如何解读自身经历。您必须从以下三个类别中至少选择一个核心信念：“无助信念”、“不被爱信念”和“无价值信念”。")
        core_belief_description: str = Field(
            ...,
            description="鉴于你选择的核心信念，请从所选的核心信念类别中选择一个或多个描述：如果是无助的信念，请从“我无助”、“我无能”、“我无能为力、软弱、脆弱”、“我是一个受害者”、“我需要帮助”、“我被困住了”、“我失控了”、“我是一个失败者、一个废物”、“我有缺陷”中至少选择一个。如果是不可爱的信念，请从“我不可爱”、“我没有吸引力”、“我不受欢迎、不受欢迎”、“我注定会被拒绝”、“我注定会被抛弃”、“我注定会孤独”中至少选择一个。如果是毫无价值的信念，请从“我毫无价值、是个废物”、“我不道德”、“我很坏——危险、有毒、邪恶”、“我不配活下去”中至少选择一个。")
        intermediate_beliefs: str = Field(
            ...,
            description="这些信念虽然不如核心信念那样根深蒂固，但仍然在一个人如何理解世界和与世界互动方面发挥着重要作用。它们通常以态度、规则和假设的形式出现。")
        intermediate_beliefs_during_depression: str = Field(
            ...,
            description="该字段指的是在抑郁发作期间特别活跃或突出的中间信念。其目的是了解这些信念如何在抑郁发作期间改变或影响个体的思维和行为。")
        coping_strategies: str = Field(
            ...,
            description="应对策略是指一个人用来处理压力或负面情绪的方法。这既包括健康的策略（例如运动、寻求社会支持），也包括不健康的策略（例如药物滥用、逃避）。")
        cognitive_models: List[CognitiveModel] = Field(
            ...,
            description="你必须根据要求提供至少 3 个不同的认知模型。")
