"""
CLIP 文本提示词配置

正面提示词：描述高光画面特征 → 得分高
负面提示词：描述低质量/无聊画面 → 得分低
最终 CLIP 分数 = mean(正面相似度) - mean(负面相似度)

可根据具体场景调优提示词，无需改动代码。
"""

# 正面提示词：描述希望提取的画面特征
POSITIVE_PROMPTS = [
    "an exciting and dynamic scene",
    "intense physical activity",
    "passionate and intimate moment",
    "dramatic close-up shot",
    "visually striking composition",
    "high energy movement",
    "emotional facial expression",
    "aesthetically beautiful scene",
]

# 负面提示词：描述需要过滤的画面特征
NEGATIVE_PROMPTS = [
    "a boring static scene with nothing happening",
    "blurry out of focus image",
    "black screen or blank frame",
    "text overlay advertisement watermark",
    "person talking to camera interview",
    "menu screen or title card",
    "low quality grainy footage",
]
