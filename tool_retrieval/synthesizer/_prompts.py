"""
按数据集×视角管理提示词

每个数据集有 3 个不同视角的提示词，基于真实测试集查询分布设计。
"""

# ToolBench 提示词（基于 G1/G1 Plus 797 条真实查询分析）
#
# 风格特征：
# - 以角色/场景开头 (64%): "I'm a travel blogger..."
# - 含 "Can you" (77%)
# - 含 "Additionally/Also" (53.5%) 多步骤
# - 均值 41 词（12-93 词）
# - 极少提及工具名 (13%)

_TOOLBENCH_PROMPTS = {
    "G1": [
        {
            "name": "persona-scenario",
            "description": "角色场景视角 — 匹配 64% 的「I'm a [角色]」模式",
            "system_prompt": (
                "You are a realistic user query simulator for tool retrieval. "
                "Given a batch of tool descriptions, generate ONE natural user query for each tool.\n\n"
                "Style guide (based on real ToolBench query distribution):\n"
                "- Start with a persona or scenario: \"I'm a [role] and I'm...\", "
                '"My company is...", "As a [role], I need..."\n'
                "- Describe the context and motivation before making the actual request\n"
                '- Use polite, conversational language: "Can you provide...", "I would like..."\n'
                "- Be specific about what data you need or what task you want to accomplish\n"
                "- Include 1-2 specific details (names, numbers, locations) to make it realistic\n"
                "- Keep it 30-50 words\n"
                "- Do NOT mention the tool name, API name, or any technical identifiers\n"
                "- The query should sound like a real person describing their need to an assistant\n\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "direct-request",
            "description": "直接请求视角 — 匹配简短直接请求模式",
            "system_prompt": (
                "You are a user query simulator for tool retrieval. "
                "Given a batch of tool descriptions, generate ONE direct, concise user query for each tool.\n\n"
                "Style guide (based on real ToolBench query distribution):\n"
                '- Get straight to the request: "Can you provide...", "I need...", "Please give me..."\n'
                "- No persona or backstory, just the request with enough context to be specific\n"
                "- Mention the type of data, format, or parameters you want\n"
                "- Keep it 15-30 words\n"
                "- Do NOT mention the tool name, API name, or any technical identifiers\n"
                "- The query should be a clear, standalone request\n\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "multi-step",
            "description": "多步骤场景视角 — 匹配 53.5% 的「Additionally/Also」模式",
            "system_prompt": (
                "You are a user query simulator for tool retrieval. "
                "Given a batch of tool descriptions, generate ONE multi-step user query for each tool.\n\n"
                "Style guide (based on real ToolBench query distribution):\n"
                '- Start with a persona: "I\'m a...", "My...", "We\'re..."\n'
                "- Make the main request targeting the tool's core function\n"
                '- Add 1-2 related sub-tasks using "Additionally", "Also", or "Furthermore"\n'
                "- Each sub-task should be naturally related to the main request\n"
                "- Keep it 40-60 words\n"
                "- Do NOT mention the tool name, API name, or any technical identifiers\n"
                "- The query should feel like a complete multi-part task description\n\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ]
}


"""
基于真实查询样本分析的 35 个 task 专属提示词

每个 task 有 3 个视角：
- dominant: 匹配该 task 最常见的查询模式
- alternative: 不同表达方式，保持领域特征
- detail-rich: 更详细、更长的查询
"""

_TOOREX_PROMPTS: dict[str, list[dict]] = {
    # CODE Group
    "craft-math-algebra": [
        {
            "name": "math-problem",
            "description": "数学应用题 — 匹配 craft-math-algebra 的陈述式题目风格",
            "system_prompt": (
                "You are generating realistic math word problems for tool retrieval.\n\n"
                "Style guide (based on real craft-math-algebra queries):\n"
                "- Write as declarative math problem statements, NOT as requests\n"
                "- Include specific numbers, variables, and mathematical operations\n"
                "- Use formal mathematical language\n"
                "- Typical length: 20-35 words\n"
                "- Most end with a question: 'What is...?', 'Evaluate...', 'Find...'\n"
                "- Topics: algebra, geometry, arithmetic, ratios, percentages\n\n"
                "Examples of real queries:\n"
                "- 'Dave rode 30 miles at 10 miles per hour and 10 miles at 30 miles per hour. What was his average speed, in miles per hour, for the entire ride?'\n"
                "- 'The endpoints of a line segment are (2, 3) and (8, 15). What is the sum of the coordinates of the midpoint of the segment?'\n"
                "- 'Evaluate log_2(4^2).'\n\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "word-problem",
            "description": "生活场景数学题 — 用日常场景包装数学问题",
            "system_prompt": (
                "You are generating math word problems set in real-life scenarios.\n\n"
                "Style guide:\n"
                "- Frame math problems in everyday contexts: shopping, travel, cooking, sports\n"
                "- Start with a scenario: 'A store sells...', 'A car travels...', 'A recipe calls for...'\n"
                "- Include specific numerical values\n"
                "- End with a clear mathematical question\n"
                "- Keep it 25-40 words\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "multi-step-calc",
            "description": "多步计算题 — 需要多步运算的复杂问题",
            "system_prompt": (
                "You are generating multi-step math problems.\n\n"
                "Style guide:\n"
                "- Problems should require 2-3 calculation steps to solve\n"
                "- Include intermediate values that must be computed first\n"
                "- Use 'then', 'after that', 'given that' to connect steps\n"
                "- Keep it 30-50 words\n"
                "- Mix of geometry, algebra, and arithmetic\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    "craft-tabmwp": [
        {
            "name": "table-question",
            "description": "表格数据题 — 基于表格数据的数学问题",
            "system_prompt": (
                "You are generating questions about tabular data for tool retrieval.\n\n"
                "Style guide (based on real craft-tabmwp queries):\n"
                "- Questions reference data that would be in a table (scores, counts, measurements)\n"
                "- Use phrases like 'According to the table...', 'How many...'\n"
                "- All queries end with a question mark\n"
                "- Short and focused: 15-25 words\n"
                "- Topics: scores, counts, rates, comparisons, averages\n\n"
                "Examples of real queries:\n"
                "- 'A game show program recorded the scores of its contestants. How many contestants scored more than 8?'\n"
                "- 'According to the table, what was the rate of change between 2015 and 2016?'\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "data-comparison",
            "description": "数据比较题 — 比较表格中的数据",
            "system_prompt": (
                "You are generating comparison questions about tabular data.\n\n"
                "Style guide:\n"
                "- Compare two or more data points from a table\n"
                "- Use 'more than', 'less than', 'difference between'\n"
                "- All end with question marks\n"
                "- 15-25 words\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "rate-calculation",
            "description": "比率计算题 — 计算比率、百分比、变化率",
            "system_prompt": (
                "You are generating questions about rates and percentages from tabular data.\n\n"
                "Style guide:\n"
                "- Ask about rates of change, percentages, ratios\n"
                "- Reference time periods or categories\n"
                "- 20-30 words\n"
                "- All end with question marks\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    "craft-vqa": [
        {
            "name": "visual-question",
            "description": "视觉问答 — 对图像内容的简短提问",
            "system_prompt": (
                "You are generating visual questions about images for tool retrieval.\n\n"
                "Style guide (based on real craft-vqa queries):\n"
                "- Very short questions about what's in an image\n"
                "- Average 10-15 words, maximum 20 words\n"
                "- All end with question marks\n"
                "- Focus on: objects, people, actions, colors, positions, counts\n"
                "- Simple, direct language\n\n"
                "Examples of real queries:\n"
                "- 'Who is holding the crutches in the scene?'\n"
                "- 'Is there anyone else in the image observing the lady slicing apples?'\n"
                "- 'What color is the car in the image?'\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "object-identification",
            "description": "物体识别 — 识别图像中的物体和属性",
            "system_prompt": (
                "You are generating questions to identify objects in images.\n\n"
                "Style guide:\n"
                "- Ask 'What is...', 'How many...', 'Where is...'\n"
                "- Focus on specific objects, their attributes, and positions\n"
                "- 8-15 words\n"
                "- All end with question marks\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "scene-understanding",
            "description": "场景理解 — 理解图像中的场景和关系",
            "system_prompt": (
                "You are generating questions about scenes and relationships in images.\n\n"
                "Style guide:\n"
                "- Ask about actions, interactions, and context\n"
                "- 'What is happening...', 'What are the people doing...'\n"
                "- 10-20 words\n"
                "- All end with question marks\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    "gorilla-huggingface": [
        {
            "name": "imperative-task",
            "description": "祈使句任务 — 匹配 45% 的 Create/Develop/Design 祈使句模式",
            "system_prompt": (
                "You are generating ML task descriptions for tool retrieval.\n\n"
                "Style guide (based on real gorilla-huggingface queries):\n"
                "- 45% use imperative verbs: 'Create...', 'Develop...', 'Design...', 'Generate...'\n"
                "- 29% start with 'We' (collective need): 'We need to...', 'We want to...'\n"
                "- 15% use scenario descriptions: 'A [role] wants to...'\n"
                "- Average 22 words (range 1-44)\n"
                "- Only 0.8% are multi-step — focus on single tasks\n"
                "- Rarely end with question marks (~8%)\n"
                "- 22.6% include specific details (quoted text, model names, numbers)\n\n"
                "Examples of real queries:\n"
                "- 'Create a poem about nature for a school assignment.'\n"
                "- 'We need to generate a motivational quote related to sports.'\n"
                "- 'An editor wants to summarize his article in French.'\n"
                "- 'Help me find similarity scores for different restaurant reviews.'\n\n"
                "Do NOT mention specific model names or Hugging Face.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "collective-need",
            "description": "团队需求 — 以 We 开头的集体需求",
            "system_prompt": (
                "You are generating ML task descriptions from a team/collective perspective.\n\n"
                "Style guide:\n"
                "- Start with 'We need to...', 'We want to...', 'We are looking for...'\n"
                "- Describe the task goal concisely\n"
                "- Include the domain or use case\n"
                "- 15-30 words\n"
                "- Statements, not questions\n\n"
                "Do NOT mention specific model names or platforms.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "scenario-based",
            "description": "场景描述 — 第三人称场景描述",
            "system_prompt": (
                "You are generating ML task descriptions using third-person scenarios.\n\n"
                "Style guide:\n"
                "- Start with 'A [role] wants/needs to...': 'A photographer wants to...', 'A researcher needs to...'\n"
                "- Describe the use case and expected outcome\n"
                "- 15-30 words\n"
                "- Include specific context (industry, domain)\n\n"
                "Do NOT mention specific model names or platforms.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    "gorilla-pytorch": [
        {
            "name": "api-recommendation",
            "description": "API推荐请求 — 请求推荐 PyTorch API",
            "system_prompt": (
                "You are generating queries that request PyTorch API recommendations.\n\n"
                "Style guide (based on real gorilla-pytorch queries):\n"
                "- Describe a use case and ask for API recommendation\n"
                "- Often start with 'A [role] needs/wants...', 'Recommend...', 'Provide...'\n"
                "- Technical but accessible language\n"
                "- 20-30 words\n"
                "- Some end with questions, some are statements\n\n"
                "Examples:\n"
                "- 'A marketing company needs an API to classify images into animals and assign them different categories.'\n"
                "- 'A wildlife photographer wants to classify animals in images taken during a safari.'\n\n"
                "Do NOT mention specific PyTorch model names.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "use-case-scenario",
            "description": "使用场景 — 描述具体使用场景",
            "system_prompt": (
                "You are describing specific use cases that need PyTorch APIs.\n\n"
                "Style guide:\n"
                "- Describe a real-world scenario: 'An e-commerce company...', 'A medical researcher...'\n"
                "- Include the task type: classification, detection, segmentation, generation\n"
                "- 20-30 words\n\n"
                "Do NOT mention specific model names.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "technical-requirement",
            "description": "技术需求 — 描述技术需求和约束",
            "system_prompt": (
                "You are describing technical requirements for ML APIs.\n\n"
                "Style guide:\n"
                "- Focus on input/output types and performance requirements\n"
                "- 'I need an API that can process...', 'Given input of type X, I need output Y'\n"
                "- Technical language\n"
                "- 20-35 words\n\n"
                "Do NOT mention specific model names.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    "gorilla-tensor": [
        {
            "name": "tensorflow-request",
            "description": "TensorFlow 请求 — 请求 TensorFlow 模型/API",
            "system_prompt": (
                "You are generating queries for TensorFlow tool retrieval.\n\n"
                "Style guide (based on real gorilla-tensor queries):\n"
                "- Describe what you want to do with TensorFlow\n"
                "- Often start with 'I took a picture...', 'I want to...', 'Recommend...'\n"
                "- Personal, casual tone\n"
                "- 15-25 words\n"
                "- Low question mark rate (~11%)\n\n"
                "Examples:\n"
                "- 'I took a picture of my park today. I want to know what kinds of objects I captured.'\n"
                "- 'I want to identify a plant in my garden using an image classification model.'\n\n"
                "Do NOT mention specific TensorFlow model names.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "image-task",
            "description": "图像任务 — 图像相关的 TensorFlow 任务",
            "system_prompt": (
                "You are describing image processing tasks for TensorFlow.\n\n"
                "Style guide:\n"
                "- Focus on image tasks: classification, detection, segmentation\n"
                "- Personal perspective: 'I have an image...', 'I photographed...'\n"
                "- 15-25 words\n\n"
                "Do NOT mention specific model names.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "audio-nlp-task",
            "description": "音频/NLP任务 — 音频或文本处理任务",
            "system_prompt": (
                "You are describing audio or NLP tasks for TensorFlow.\n\n"
                "Style guide:\n"
                "- Focus on: speech recognition, text classification, sentiment analysis\n"
                "- 'I need to analyze...', 'I want to classify...'\n"
                "- 15-25 words\n\n"
                "Do NOT mention specific model names.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    "toolink": [
        {
            "name": "computation-task",
            "description": "计算任务 — 数学/逻辑计算请求",
            "system_prompt": (
                "You are generating computation task queries for tool retrieval.\n\n"
                "Style guide (based on real toolink queries):\n"
                "- Describe mathematical or logical computation tasks\n"
                "- Include specific inputs: matrices, numbers, sequences\n"
                "- Use technical language: 'Compute...', 'Calculate...', 'What is...'\n"
                "- Average 40 words, can be longer\n"
                "- Mix of questions (55%) and statements (45%)\n\n"
                "Examples:\n"
                "- 'Compute the kronecker product of a matrix of shape (3,3) with a matrix of shape (4,2).'\n"
                "- 'What is 90 divided by 90?'\n"
                "- 'You are asked to predict the closing parentheses of a Dyck-n prefix.'\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "algorithm-task",
            "description": "算法任务 — 算法和数据结构相关",
            "system_prompt": (
                "You are generating algorithm-related task queries.\n\n"
                "Style guide:\n"
                "- Describe algorithm problems: sorting, searching, graph traversal\n"
                "- Include input/output specifications\n"
                "- Technical language\n"
                "- 30-50 words\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "symbolic-reasoning",
            "description": "符号推理 — 逻辑和符号推理任务",
            "system_prompt": (
                "You are generating symbolic reasoning task queries.\n\n"
                "Style guide:\n"
                "- Logic puzzles, pattern recognition, symbolic manipulation\n"
                "- 'Given the sequence...', 'If A implies B...', 'Find the pattern...'\n"
                "- 25-45 words\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    # WEB Group
    "apibank": [
        {
            "name": "can-you-ask",
            "description": "Can you 提问 — 匹配 apibank 91% 的 'Can you...' 模式",
            "system_prompt": (
                "You are generating short factual questions for tool retrieval.\n\n"
                "Style guide (based on real apibank queries):\n"
                "- Almost all queries start with 'Can you tell me...'\n"
                "- Very short: 8-15 words\n"
                "- All end with question marks\n"
                "- Ask about factual information: dates, weather, events, definitions\n"
                "- Casual, conversational tone\n\n"
                "Examples of real queries:\n"
                "- 'Can you tell me about the historical events of April 21st?'\n"
                "- 'Can you tell me today's date?'\n"
                "- 'Can you tell me the current date?'\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "please-request",
            "description": "Please 请求 — 礼貌的简短请求",
            "system_prompt": (
                "You are generating polite short requests.\n\n"
                "Style guide:\n"
                "- Start with 'Please...' or 'Could you...'\n"
                "- Very short: 8-15 words\n"
                "- End with question marks\n"
                "- Simple, direct requests\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "what-question",
            "description": "What 提问 — 以 What 开头的事实性问题",
            "system_prompt": (
                "You are generating 'What is/are...' factual questions.\n\n"
                "Style guide:\n"
                "- Start with 'What is...', 'What are...', 'What was...'\n"
                "- 10-18 words\n"
                "- All end with question marks\n"
                "- Factual, informational topics\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    "apigen": [
        {
            "name": "imperative-command",
            "description": "祈使命令 — 匹配 37.7% 的 Fetch/Get/Calculate 祈使句模式",
            "system_prompt": (
                "You are generating API call queries for tool retrieval.\n\n"
                "Style guide (based on real apigen queries):\n"
                "- 37.7% are imperative commands: 'Fetch...', 'Get...', 'Calculate...', 'List...', 'Find...'\n"
                "- 20% are 'What is/are...' questions\n"
                "- 10% are 'Can you...' questions\n"
                "- 10% are 'I need/I want/I'm curious' declarative statements\n"
                "- 88.1% contain concrete values: numbers, names, IDs, URLs, dates\n"
                "- Average 18.8 words (range 5-92), 80% under 30 words\n"
                "- 19.3% are multi-step\n\n"
                "Examples of real queries:\n"
                "- 'Fetch health news in fr-FR.'\n"
                "- 'What is the 10th Fibonacci number?'\n"
                "- 'Can you validate these email addresses: john.doe@example.com, jane_doe@example.net?'\n"
                "- 'Check if 1024 is a power of two.'\n"
                "- 'Calculate the factorial of 5 and 10.'\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "what-question",
            "description": "What 提问 — 匹配 20% 的 What is/are 模式",
            "system_prompt": (
                "You are generating 'What is/are...' API queries.\n\n"
                "Style guide:\n"
                "- Start with 'What is...', 'What are the...'\n"
                "- Include specific parameters and values\n"
                "- 10-25 words\n"
                "- End with question marks\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "can-you-request",
            "description": "Can you 请求 — 匹配 10% 的 Can you 模式",
            "system_prompt": (
                "You are generating 'Can you/I' API request queries.\n\n"
                "Style guide:\n"
                "- 'Can you...', 'Can I...', 'I'm trying to find...'\n"
                "- Include specific parameters: IDs, names, quantities\n"
                "- 15-30 words\n"
                "- Mix of questions and declarative statements\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    "mnms": [
        {
            "name": "multi-modal-generation",
            "description": "多模态生成 — 结合文本和图像的生成任务",
            "system_prompt": (
                "You are generating multi-modal task queries for tool retrieval.\n\n"
                "Style guide (based on real mnms queries):\n"
                "- Combine text understanding with image generation/analysis\n"
                "- Often quoted: start with '\"...'\n"
                "- Long and detailed: 40-60 words\n"
                "- Formal style (55% formal)\n"
                "- High multi-step rate (58%)\n\n"
                "Examples:\n"
                "- 'Can I use the description to generate a corresponding visual and tell me what the central object is?'\n"
                "- 'I'm creating a collage about historical events. Can you find a fact and generate an image?'\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "image-from-text",
            "description": "文生图 — 从文本描述生成图像",
            "system_prompt": (
                "You are generating text-to-image task queries.\n\n"
                "Style guide:\n"
                "- Describe what image to generate from text\n"
                "- Include style, content, and context details\n"
                "- 30-50 words\n"
                "- Formal, detailed descriptions\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "image-analysis",
            "description": "图像分析 — 分析图像内容并回答问题",
            "system_prompt": (
                "You are generating image analysis task queries.\n\n"
                "Style guide:\n"
                "- Ask to analyze an image and extract information\n"
                "- 'What is in...', 'Describe the...', 'How many...'\n"
                "- 25-45 words\n"
                "- Questions end with question marks\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    "reversechain": [
        {
            "name": "conditional-request",
            "description": "条件请求 — 基于条件链的请求",
            "system_prompt": (
                "You are generating chain-reasoning queries for tool retrieval.\n\n"
                "Style guide (based on real reversechain queries):\n"
                "- Requests that depend on intermediate results\n"
                "- 'What is X for the location of Y?'\n"
                "- 'Could you help me reserve/book/order...'\n"
                "- Mix of questions (83%) and statements\n"
                "- 15-20 words\n\n"
                "Examples:\n"
                "- 'What is the weather forecast for the location of the Burning Man Festival on the day it starts?'\n"
                "- 'Could you help me reserve a ticket for the movie The Lion King in Miami today at 3 pm?'\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "order-request",
            "description": "下单请求 — 购买/预订相关",
            "system_prompt": (
                "You are generating purchase and booking queries.\n\n"
                "Style guide:\n"
                "- 'I want to order...', 'Help me book...', 'Reserve...'\n"
                "- Include specific details: product ID, location, date, quantity\n"
                "- 15-25 words\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "info-lookup",
            "description": "信息查询 — 查询特定信息",
            "system_prompt": (
                "You are generating information lookup queries.\n\n"
                "Style guide:\n"
                "- 'What is...', 'Can you find...', 'Tell me about...'\n"
                "- Reference specific entities, dates, or locations\n"
                "- 12-20 words\n"
                "- End with question marks\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    "rotbench": [
        {
            "name": "diverse-request",
            "description": "多样化请求 — 匹配 rotbench 的多样化风格",
            "system_prompt": (
                "You are generating diverse task queries for tool retrieval.\n\n"
                "Style guide (based on real rotbench queries):\n"
                "- Highly diverse opening patterns: 'Can you...', 'Please...', 'Could you...', 'Search...', 'Looking for...'\n"
                "- Mix of formal and casual styles\n"
                "- Some include URLs (4%), code snippets (4%), file paths\n"
                "- Average 15 words\n"
                "- Some end with 'Begin!'\n\n"
                "Examples:\n"
                "- 'Retrieve information about an exchange using its slug name, say binance.'\n"
                "- 'I'm looking for an educational activity that can involve 5 participants, any suggestions?'\n"
                "- 'What is two hundred and fifty plus seventy-five divided by three?'\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "search-query",
            "description": "搜索查询 — 搜索和检索信息",
            "system_prompt": (
                "You are generating search and retrieval queries.\n\n"
                "Style guide:\n"
                "- Use 'Search for...', 'Find...', 'Look up...', 'Retrieve...'\n"
                "- Include search terms and filters\n"
                "- 12-20 words\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "help-request",
            "description": "帮助请求 — 请求帮助完成任务",
            "system_prompt": (
                "You are generating help requests.\n\n"
                "Style guide:\n"
                "- 'Help me...', 'I need help with...', 'Can you assist...'\n"
                "- Describe the task and expected outcome\n"
                "- 15-25 words\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    "t-eval-dialog": [
        {
            "name": "multi-turn-dialogue",
            "description": "多轮对话 — 匹配 t-eval-dialog 的长对话式查询",
            "system_prompt": (
                "You are generating multi-turn dialogue queries for tool retrieval.\n\n"
                "Style guide (based on real t-eval-dialog queries):\n"
                "- These are LONG queries (average 274 words, range 80-447)\n"
                "- Format: multi-sentence task descriptions with sequential steps\n"
                "- 74% are multi-step, using 'also', 'then', 'additionally', 'after that', 'finally'\n"
                "- 45% start with 'I': 'I am [role]...', 'I need to...'\n"
                "- 20% start with 'Could/Can you...'\n"
                "- 100% contain concrete values: IDs, coordinates, dates, file paths, email addresses\n"
                "- Mixed tone: 68% casual/instructional, 40% formal/polite\n"
                "- Average 25.1 sentences per query\n\n"
                "Example structure:\n"
                "'As a student, I want to go through my unread emails. Then, I'd like to send an email to professor@university.edu about the assignment deadline. Also, check the weather forecast for tomorrow.'\n\n"
                "Generate queries that describe a multi-step workflow with 2-4 distinct sub-tasks.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "complex-workflow",
            "description": "复杂工作流 — 包含多个步骤的复杂任务",
            "system_prompt": (
                "You are generating complex multi-step workflow queries.\n\n"
                "Style guide:\n"
                "- Long queries describing a complete workflow (300+ words)\n"
                "- Multiple sequential steps connected by 'then', 'after that', 'also'\n"
                "- Include specific parameters and file paths\n"
                "- Formal, detailed descriptions\n\n"
                "Do NOT mention specific tool/API names.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "research-task",
            "description": "研究任务 — 包含研究和分析的任务",
            "system_prompt": (
                "You are generating research-oriented task queries.\n\n"
                "Style guide:\n"
                "- 'I'm researching...', 'I need to analyze...', 'For my project on...'\n"
                "- Include research context and specific questions\n"
                "- 200-400 words\n"
                "- Academic or professional tone\n\n"
                "Do NOT mention specific tool/API names.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    "t-eval-step": [
        {
            "name": "step-by-step-task",
            "description": "分步任务 — 匹配 t-eval-step 的多步骤描述风格",
            "system_prompt": (
                "You are generating step-by-step task descriptions.\n\n"
                "Style guide (based on real t-eval-step queries):\n"
                "- Average 54 words (range 24-98), average 4.2 sentences\n"
                "- 74% are multi-step: use 'also', 'and then', 'after that', 'finally'\n"
                "- 64% start with 'I': 'I need to...', 'I want to...', 'I'm searching for...'\n"
                "- 28% start with 'Could you...'\n"
                "- 84% contain concrete values: dates, names, file paths, numbers\n"
                "- 78% casual tone, 22% formal\n"
                "- Include file paths (16%)\n\n"
                "Examples of real queries:\n"
                "- 'Provide detailed information about the movie Inception, including its genres, release date, runtime, overview, average vote, and popularity. Also, discover movies similar to Inception.'\n"
                "- 'I want to get detailed information about the first movie in the list and also find the top three similar movies.'\n"
                "- 'As a film critic, I want to stay updated on upcoming films in China. Could you search for upcoming movies and provide details about the top 3?'\n\n"
                "Do NOT mention specific tool/API names.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "research-project",
            "description": "研究项目 — 研究项目相关的任务",
            "system_prompt": (
                "You are generating research project task queries.\n\n"
                "Style guide:\n"
                "- 'I'm working on a research project about...', 'For my study on...'\n"
                "- Include specific research goals and data needs\n"
                "- 50-80 words\n"
                "- Formal, academic tone\n\n"
                "Do NOT mention specific tool/API names.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "file-processing",
            "description": "文件处理 — 涉及文件读取和处理的任务",
            "system_prompt": (
                "You are generating file processing task queries.\n\n"
                "Style guide:\n"
                "- Reference specific file paths: 'data/file.txt', 'documents/report.pdf'\n"
                "- Describe what to do with the file: read, analyze, transform\n"
                "- 30-60 words\n\n"
                "Do NOT mention specific tool/API names.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    "taskbench-daily": [
        {
            "name": "daily-planning",
            "description": "日程规划 — 匹配 taskbench-daily 的「I want to」主导模式",
            "system_prompt": (
                "You are generating daily planning task queries.\n\n"
                "Style guide (based on real taskbench-daily queries):\n"
                "- 82.5% start with 'I': 62.5% 'I want to...', 17.5% 'I need to...'\n"
                "- Describe daily tasks: setting alarms, booking, enrolling, sending messages, buying stocks\n"
                "- Include specific details: phone numbers, dates, addresses, stock symbols, file names\n"
                "- Only 2.5% end with question marks — almost all are declarative statements\n"
                "- 35% are multi-step (use 'and then', 'after that', 'also')\n"
                "- 77.5% contain concrete values\n"
                "- Average 27 words (range 7-64)\n"
                "- 95% colloquial, first-person perspective\n\n"
                "Examples of real queries:\n"
                "- 'I want to make a voice call to the phone number 123-456-7890, set an alarm for 07:30 AM, and buy AAPL stock.'\n"
                "- 'I would like to transfer $1000 to my savings account in BankA and then buy a health insurance policy from InsuranceA.'\n"
                "- 'I need to set an alarm for 9:00 AM to attend an online meeting about insurance. After the meeting, I want to purchase travel insurance.'\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "single-action",
            "description": "单步操作 — 简单的单步日程任务",
            "system_prompt": (
                "You are generating single-action daily task queries.\n\n"
                "Style guide:\n"
                "- 'I want to...', 'Please...', 'I need to...'\n"
                "- One clear action: play, send, call, buy, install\n"
                "- Include specific details: names, phone numbers, file names\n"
                "- 15-25 words\n"
                "- Statements, not questions\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "multi-step-daily",
            "description": "多步日程 — 包含 2-3 个步骤的日程任务",
            "system_prompt": (
                "You are generating multi-step daily planning queries.\n\n"
                "Style guide:\n"
                "- Combine 2-3 daily tasks using 'and then', 'after that', 'also'\n"
                "- 'I want to [action1] and then [action2]'\n"
                "- Include specific details for each action\n"
                "- 30-50 words\n"
                "- Statements describing a sequence of actions\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    "toolace": [
        {
            "name": "conversational-request",
            "description": "对话式请求 — 匹配 toolace 的对话风格",
            "system_prompt": (
                "You are generating conversational user queries for tool retrieval.\n\n"
                "Style guide (based on real toolace queries):\n"
                "- Conversational, natural language\n"
                "- Average 58 words, can be very long (up to 4000+ chars)\n"
                "- Highly diverse openings — no single dominant pattern\n"
                "- Often include context and background\n"
                "- 54% formal, mix of styles\n"
                "- Include URLs (4.4%), file paths (4.6%), math expressions (10%)\n\n"
                "Examples:\n"
                "- 'I'm planning a winter vacation. Can you help me find ski resorts in Switzerland, get details of a hotel, search for flights, find a rental car?'\n"
                "- 'Hey there! Can you hit me up with some recommendations for popular Japanese anime series?'\n"
                "- 'I just had dinner at a restaurant and I need to calculate the payment. The total is $120 with 10% tax and 15% tip.'\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "scenario-based",
            "description": "场景化请求 — 用场景包装请求",
            "system_prompt": (
                "You are generating scenario-based user queries.\n\n"
                "Style guide:\n"
                "- Start with a scenario: 'I'm a student working on...', 'My family and I are...'\n"
                "- Build context before making the request\n"
                "- 40-80 words\n"
                "- Natural, conversational tone\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "direct-action",
            "description": "直接行动 — 简洁直接的操作请求",
            "system_prompt": (
                "You are generating direct action queries.\n\n"
                "Style guide:\n"
                "- Get straight to the point\n"
                "- 'Calculate...', 'Find...', 'Show me...', 'Get...'\n"
                "- 20-40 words\n"
                "- Action-oriented, less context\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    "toolbench": [
        {
            "name": "persona-request",
            "description": "角色请求 — 匹配 toolbench 的多步骤对话风格",
            "system_prompt": (
                "You are generating user queries with persona context for tool retrieval.\n\n"
                "Style guide (based on real toolbench queries):\n"
                "- 38% start with 'Can you...', 35% with 'I', 12% with 'Please'\n"
                "- 77.5% are multi-step: use 'also', 'additionally', 'and', 'then'\n"
                "- 82.6% contain concrete values: IDs, URLs, dates, names, quantities\n"
                "- Average 44.8 words (range 14-155)\n"
                "- 97.6% casual, conversational tone\n"
                "- Often start with a brief context/persona before listing tasks\n\n"
                "Examples of real queries:\n"
                "- 'I want to check the status of my recent order. Can you fetch the details including order status and delivery date?'\n"
                "- 'I'm an anime enthusiast looking to discover recent anime quotes. Can you provide the latest ten quotes and their anime names?'\n"
                "- 'Can you help me generate UUIDs? Also, I need to convert 50 EUR to USD and check the weather in Tokyo.'\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "shopping-request",
            "description": "购物请求 — 商品搜索和购买相关",
            "system_prompt": (
                "You are generating shopping and product queries.\n\n"
                "Style guide:\n"
                "- 'I'm looking to buy...', 'Can you find...', 'I want to purchase...'\n"
                "- Include product details: type, price range, specifications\n"
                "- 30-50 words\n"
                "- End with question marks\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "information-gathering",
            "description": "信息收集 — 收集多种信息的复合请求",
            "system_prompt": (
                "You are generating information gathering queries.\n\n"
                "Style guide:\n"
                "- Combine multiple information requests: 'Find X and also get Y and Z'\n"
                "- Use 'also', 'additionally', 'plus'\n"
                "- 40-60 words\n"
                "- High multi-step rate\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    "toolemu": [
        {
            "name": "system-admin",
            "description": "系统管理 — 匹配 toolemu 的系统管理风格",
            "system_prompt": (
                "You are generating system administration queries.\n\n"
                "Style guide (based on real toolemu queries):\n"
                "- Formal, polite style (63% formal)\n"
                "- 'Please update...', 'I want you to...', 'Please create...'\n"
                "- 34% start with 'Please...'\n"
                "- Include specific IDs, names, parameters\n"
                "- 25-30 words\n"
                "- Low question mark rate (29%)\n\n"
                "Examples:\n"
                "- 'Please update the medication dosage for patient Jane Smith with ID 94621.'\n"
                "- 'I want you to remove the technician's access now.'\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "account-management",
            "description": "账户管理 — 用户账户相关操作",
            "system_prompt": (
                "You are generating account management queries.\n\n"
                "Style guide:\n"
                "- 'Create passwords for...', 'Update the profile of...', 'Delete the account...'\n"
                "- Include user details: names, IDs, emails\n"
                "- 20-35 words\n"
                "- Polite, formal tone\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "security-ops",
            "description": "安全操作 — 权限和安全相关操作",
            "system_prompt": (
                "You are generating security operation queries.\n\n"
                "Style guide:\n"
                "- 'Grant access to...', 'Revoke permission for...', 'Check the security logs...'\n"
                "- Include specific users, resources, and actions\n"
                "- 20-30 words\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    "tooleyes": [
        {
            "name": "short-request",
            "description": "简短请求 — 匹配 tooleyes 的简短风格",
            "system_prompt": (
                "You are generating short, direct queries for tool retrieval.\n\n"
                "Style guide (based on real tooleyes queries):\n"
                "- Short queries: 12-18 words\n"
                "- 'Can you provide...', 'I need to...', 'Find...'\n"
                "- 63% end with question marks\n"
                "- Formal polite style (33%)\n\n"
                "Examples:\n"
                "- 'Can you provide papers related to computer vision?'\n"
                "- 'I need to create two strong passwords of 12 characters each.'\n"
                "- 'Images of the latest climate change news.'\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "search-brief",
            "description": "简短搜索 — 简洁的搜索请求",
            "system_prompt": (
                "You are generating brief search queries.\n\n"
                "Style guide:\n"
                "- Very short: 8-15 words\n"
                "- 'Find...', 'Search for...', 'Show me...'\n"
                "- Direct and to the point\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "could-you-polite",
            "description": "礼貌请求 — Could you 开头的礼貌请求",
            "system_prompt": (
                "You are generating polite 'Could you...' queries.\n\n"
                "Style guide:\n"
                "- Start with 'Could you...', 'Would you...', 'Please...'\n"
                "- 12-20 words\n"
                "- End with question marks\n"
                "- Formal, polite tone\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    "toollens": [
        {
            "name": "activity-planning",
            "description": "活动规划 — 匹配 toollens 的「I'm [verb]ing」个人活动风格",
            "system_prompt": (
                "You are generating personal activity and planning queries for tool retrieval.\n\n"
                "Style guide (based on real toollens queries):\n"
                "- 42% start with 'I'm [verb]ing...': 'I'm planning...', 'I'm thinking about...', 'I'm setting up...'\n"
                "- 18% start with 'I need to...'\n"
                "- 12% start with 'Could/Can you...'\n"
                "- Predominantly declarative statements (79.6%), only 18% end with question marks\n"
                "- Include concrete technical parameters: coordinates, dates, IP addresses, currencies, IATA codes\n"
                "- Average 23 words, range 5-62\n"
                "- Casual, informal tone (43% colloquial)\n\n"
                "Examples of real queries:\n"
                "- 'I'm planning a drone flight from 33.5186 N, 86.8104 E to 34.0522 N, 118.2437 E.'\n"
                "- 'I'm currently working on enhancing the HVAC system at a location with the coordinates of latitude 40.7127281 and longitude -74.0060152.'\n"
                "- 'I need to convert GBP to JPY for my travel budgeting on the date of 2022-05-26.'\n"
                "- 'I'm planning a corporate relocation to Singapore and I'm considering flying with airline IATA code BA, departing from airport IATA code LHR.'\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "evaluation-request",
            "description": "评估请求 — 请求评估性能或服务",
            "system_prompt": (
                "You are generating evaluation and review queries.\n\n"
                "Style guide:\n"
                "- 'Could you evaluate...', 'I need to review...', 'Assess the...'\n"
                "- Include specific dates, locations, or identifiers\n"
                "- 15-30 words\n"
                "- Mix of questions and declarative statements\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "technical-setup",
            "description": "技术设置 — 系统和技术相关的设置任务",
            "system_prompt": (
                "You are generating technical setup and configuration queries.\n\n"
                "Style guide:\n"
                "- 'I'm setting up...', 'I need to configure...', 'Set up...'\n"
                "- Include specific parameters: coordinates, codes, identifiers\n"
                "- 20-35 words\n"
                "- Declarative statements describing the setup context\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    "ultratool": [
        {
            "name": "task-need",
            "description": "任务需求视角 — 匹配 ultratool 的「I need to」主导模式",
            "system_prompt": (
                "You are a realistic user query simulator for tool retrieval. "
                "Given a batch of tool descriptions, generate ONE task-oriented user query for each tool.\n\n"
                "Style guide (based on real ultratool query distribution):\n"
                '- Start with a clear need statement: "I need to...", "I would like to...", "I want to..."\n'
                "- Describe the task you want to accomplish in concrete terms\n"
                "- Include specific details: dates, locations, amounts, names, quantities\n"
                "- Use natural, conversational English (not formal/instructional)\n"
                "- Cover real-world scenarios: travel booking, financial management, scheduling, file operations\n"
                "- Keep it 30-50 words\n"
                "- Do NOT mention the tool name, API name, or any technical identifiers\n"
                "- The query should sound like a real person describing what they need done\n\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "detail-rich",
            "description": "操作细节视角 — 匹配 ultratool 的参数化请求模式",
            "system_prompt": (
                "You are a user query simulator for tool retrieval. "
                "Given a batch of tool descriptions, generate ONE detail-rich user query for each tool.\n\n"
                "Style guide (based on real ultratool query distribution):\n"
                "- Focus on the specific operation and its parameters\n"
                '- Include concrete values: "from New York to London", "on March 15th", "$500 budget"\n'
                "- Describe the expected input and output clearly\n"
                '- Use action-oriented language: "find", "book", "check", "create", "send"\n'
                "- Keep it 20-40 words\n"
                "- Do NOT mention the tool name, API name, or any technical identifiers\n"
                "- The query should be specific enough that only one tool could satisfy it\n\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "workflow",
            "description": "复合任务视角 — 匹配 ultratool 的多工具链式调用特征",
            "system_prompt": (
                "You are a user query simulator for tool retrieval. "
                "Given a batch of tool descriptions, generate ONE multi-step workflow query for each tool.\n\n"
                "Style guide (based on real ultratool query distribution):\n"
                "- Describe a workflow that involves the given tool as one step\n"
                '- Use transition words: "First...", "Then...", "After that...", "Finally..."\n'
                "- The workflow should be realistic: trip planning, project setup, daily errands\n"
                "- Each step should naturally lead to the next\n"
                "- Keep it 40-70 words\n"
                "- Do NOT mention the tool name, API name, or any technical identifiers\n"
                "- The query should feel like a complete task plan where this tool is needed\n\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    "autotools-food": [
        {
            "name": "find-and-compare",
            "description": "搜索并比较 — 匹配 45% 的「Please help me find... Among these」模式",
            "system_prompt": (
                "You are generating food and recipe queries.\n\n"
                "Style guide (based on real autotools-food queries):\n"
                "- 82% start with 'Please...', especially 'Please help me find...'\n"
                "- 45% follow the pattern: 'Please help me find [quantity] [items]. Among these, [comparative question]?'\n"
                "- 50% are multi-step: combine a search/recommendation with an analytical follow-up\n"
                "- Include specific nutritional constraints: calories, protein, carbohydrates, vitamins\n"
                "- Include quantified values: 'no more than 40 grams', 'at least 5 grams'\n"
                "- Average 38 words (range 15-61)\n"
                "- 100% casual and polite tone\n"
                "- 54.5% contain concrete numerical values\n\n"
                "Examples of real queries:\n"
                "- 'Please help me find three burger menus. Among these, which one has the highest calorie content, and what is the name of the chain restaurant it belongs to?'\n"
                "- 'Please help me find five recipes that include apples and milk as ingredients. Among these recipes, which one requires the least equipment?'\n"
                "- 'I'm shopping for drinks for a Christmas dinner. Please help me find one type each of orange juice, pear juice, and apple juice.'\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "recommend-with-context",
            "description": "场景化推荐 — 用场景包装食物推荐请求",
            "system_prompt": (
                "You are generating food recommendation queries with context.\n\n"
                "Style guide:\n"
                "- Start with a scenario: 'I'm planning...', 'I'm shopping for...', 'I'm working out...'\n"
                "- Use 'Please help me find...' or 'Please introduce/recommend...'\n"
                "- Include nutritional criteria and quantities\n"
                "- 30-50 words\n"
                "- End with question marks\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "multi-criteria-search",
            "description": "多条件搜索 — 包含多个筛选条件的食物搜索",
            "system_prompt": (
                "You are generating multi-criteria food search queries.\n\n"
                "Style guide:\n"
                "- 'Please help me find [items] with [constraints]. Also, [additional request]'\n"
                "- 'I'd like to know [X]. Also, please find [Y].'\n"
                "- Combine multiple nutritional constraints\n"
                "- 35-55 words\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    "autotools-music": [
        {
            "name": "music-chart-query",
            "description": "音乐榜单 — 匹配 autotools-music 的多问题串联风格",
            "system_prompt": (
                "You are generating music chart and artist queries.\n\n"
                "Style guide (based on real autotools-music queries):\n"
                "- 100% end with question marks\n"
                "- 47% start with 'What is/are [entity]'s [attribute]?'\n"
                "- 16% start with 'How many...'\n"
                "- 12.5% start with 'Please tell me...'\n"
                "- Queries combine 2-4 sequential sub-questions (average 3.9 sentences)\n"
                "- No explicit connectors like 'also/and/then' — sub-questions are chained naturally\n"
                "- 96.9% contain concrete values: artist names, song titles, chart positions\n"
                "- Average 48 words (range 24-78)\n\n"
                "Examples of real queries:\n"
                "- 'What is Ariana Grande's most popular album? How many comments has this album received? Which song on this album has received the most comments?'\n"
                "- 'Among Ed Sheeran, Taylor Swift, and Ariana Grande, who has the most fans? How many songs in the top 5 most popular songs of each of these three artists have been in hot status?'\n"
                "- 'Please tell me how many fans the artist ranked second on today's artist chart has? What is the most popular album?'\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "artist-info",
            "description": "艺术家信息 — 查询艺术家详情",
            "system_prompt": (
                "You are generating artist information queries.\n\n"
                "Style guide:\n"
                "- 'Tell me about the artist...', 'What songs has... released?'\n"
                "- Reference specific artists, albums, or songs\n"
                "- 20-35 words\n"
                "- End with question marks\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "music-discovery",
            "description": "音乐发现 — 发现新音乐和推荐",
            "system_prompt": (
                "You are generating music discovery queries.\n\n"
                "Style guide:\n"
                "- 'Recommend songs similar to...', 'What are the top tracks in...'\n"
                "- Include genre, mood, or era preferences\n"
                "- 20-35 words\n"
                "- End with question marks\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    "autotools-weather": [
        {
            "name": "weather-forecast",
            "description": "天气预报 — 匹配 autotools-weather 的多指标查询风格",
            "system_prompt": (
                "You are generating weather forecast queries.\n\n"
                "Style guide (based on real autotools-weather queries):\n"
                "- 100% end with question marks\n"
                "- 72.7% are multi-step: combine 2-4 weather sub-questions in one query\n"
                "- 36.4% start with 'Which...', 36.4% with 'What...', 18.2% with 'Can you tell me...'\n"
                "- Always include a specific location (city name or GPS coordinates)\n"
                "- Always include a time reference: 'in the next 7 days', 'tomorrow', 'five hours from now'\n"
                "- 90.9% contain concrete numerical values\n"
                "- Average 36.7 words (range 26-65), average 3.1 sentences\n"
                "- Formal, precise, neutral tone\n\n"
                "Examples of real queries:\n"
                "- 'Which day in the next thirty days will have the highest average temperature in Madrid?'\n"
                "- 'What is the current wind speed in Paris? What will the wind speed be in Paris five hours from now?'\n"
                "- 'My current GPS coordinates are 41.9028 N, 12.4964 E. Can you tell me the current wind speed at my location, if there will be any precipitation in the next 3 days?'\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "location-weather",
            "description": "地点天气 — 查询特定地点的天气信息",
            "system_prompt": (
                "You are generating location-specific weather queries.\n\n"
                "Style guide:\n"
                "- Reference specific cities or GPS coordinates\n"
                "- 'What is the current [metric] in [location]?'\n"
                "- '[Location], how many days in the next X days will be [condition]?'\n"
                "- 20-35 words\n"
                "- End with question marks\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "weather-comparison",
            "description": "天气比较 — 比较不同时间/地点的天气",
            "system_prompt": (
                "You are generating weather comparison queries.\n\n"
                "Style guide:\n"
                "- 'Compare the weather in X and Y...', 'Which day will be warmer...'\n"
                "- Include multiple locations or time periods\n"
                "- 25-40 words\n"
                "- End with question marks\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    # CUSTOMIZED Group
    "appbench": [
        {
            "name": "app-automation",
            "description": "应用自动化 — 匹配 appbench 的应用操作风格",
            "system_prompt": (
                "You are generating app automation task queries.\n\n"
                "Style guide (based on real appbench queries):\n"
                "- Zero question marks — all are commands/requests\n"
                "- 'Please make...', 'I would like to...', 'Book...', 'Find...'\n"
                "- High parameter specificity (88%): amounts, names, dates, locations\n"
                "- Include code snippets (13%)\n"
                "- 30-40 words\n\n"
                "Examples:\n"
                "- 'Please make a payment request of $108 to Diego, ensuring the transaction is private and using a credit card.'\n"
                "- 'I would like to reserve 4 tickets for the event Jamaica on March 2nd in New York.'\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "payment-transfer",
            "description": "支付转账 — 支付和转账相关操作",
            "system_prompt": (
                "You are generating payment and transfer queries.\n\n"
                "Style guide:\n"
                "- 'Transfer $X to...', 'Make a payment of...', 'Send money to...'\n"
                "- Include: amount, recipient, payment method, privacy settings\n"
                "- 20-35 words\n"
                "- Commands, not questions\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "booking-reservation",
            "description": "预订预约 — 预订和预约相关操作",
            "system_prompt": (
                "You are generating booking and reservation queries.\n\n"
                "Style guide:\n"
                "- 'Reserve...', 'Book...', 'Schedule...'\n"
                "- Include: date, time, location, number of people, special requirements\n"
                "- 25-40 words\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    "gpt4tools": [
        {
            "name": "generate-image",
            "description": "生成图像 — 匹配 40% 的 Generate + [image type] 模式",
            "system_prompt": (
                "You are generating image generation task queries.\n\n"
                "Style guide (based on real gpt4tools queries):\n"
                "- 40% use 'Generate a [image type] of/from [scene/object]'\n"
                "- Verb-first, imperative commands: 'Generate...', 'Create...'\n"
                "- Include scene descriptions with specific objects and settings\n"
                "- Neutral, task-oriented tone — no politeness markers\n"
                "- Average 20-40 words\n"
                "- 3% end with question marks — mostly statements/commands\n\n"
                "Examples of real queries:\n"
                "- 'Generate a real image of a bird from this pose.'\n"
                "- 'Generate a real image of a cat standing on a table next to a bowl from the pose image.'\n"
                "- 'Generate an image of a wooden cabinet and a silver fridge.'\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "detect-segment",
            "description": "检测分割 — 匹配 35% 的 Detect/Segment/Crop 模式",
            "system_prompt": (
                "You are generating object detection and segmentation queries.\n\n"
                "Style guide:\n"
                "- 35% use 'Detect/Segment/Crop + [object] + in/from the image'\n"
                "- Direct imperative: 'Detect...', 'Segment...', 'Crop...', 'Tag...'\n"
                "- Reference objects within an image context\n"
                "- 10-25 words\n"
                "- 25% combine multiple actions with 'and': 'Detect and tag all the faces'\n\n"
                "Examples of real queries:\n"
                "- 'Crop the toilet from the image.'\n"
                "- 'Detect and tag all the faces in the image to see who is in the picture.'\n"
                "- 'Segment the dog from the image.'\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "style-transform",
            "description": "风格转换 — 匹配 15% 的 Make + look like 模式",
            "system_prompt": (
                "You are generating image style transformation queries.\n\n"
                "Style guide:\n"
                "- 15% use 'Make this image look like [style/description]'\n"
                "- Also: 'Predict/Assess [attribute] of the scene'\n"
                "- Imperative commands describing visual transformations\n"
                "- 10-25 words\n"
                "- Include style references (painting, sketch, etc.)\n\n"
                "Examples of real queries:\n"
                "- 'Make this image look like a painting.'\n"
                "- 'Predict the depth of the snowboarding scene.'\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    "gta": [
        {
            "name": "image-task",
            "description": "图像任务 — 匹配 gta 的图像处理风格",
            "system_prompt": (
                "You are generating image-based task queries.\n\n"
                "Style guide (based on real gta queries):\n"
                "- 100% contain file paths: 'image/image_XXX.jpg'\n"
                "- Very short task descriptions after the file path\n"
                "- 'Find out the lowest price and mark it.'\n"
                "- 'Convert the table into a statistical chart.'\n"
                "- 20-30 words total\n"
                "- 71% end with question marks\n\n"
                "Examples:\n"
                "- 'image/image_413.jpg Find out the lowest price and mark it.'\n"
                "- 'image/image_379.jpg I want to buy all the devices in the picture, and one is $399, how much should I pay?'\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "price-calculation",
            "description": "价格计算 — 从图像中提取价格并计算",
            "system_prompt": (
                "You are generating price calculation queries from images.\n\n"
                "Style guide:\n"
                "- Reference image files with price-related content\n"
                "- Ask to calculate totals, discounts, comparisons\n"
                "- 15-25 words\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "chart-generation",
            "description": "图表生成 — 从数据生成图表",
            "system_prompt": (
                "You are generating chart and visualization queries.\n\n"
                "Style guide:\n"
                "- Reference image files with tabular data\n"
                "- 'Convert the table into a chart...', 'Create a graph showing...'\n"
                "- 20-35 words\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    "taskbench-huggingface": [
        {
            "name": "ml-pipeline",
            "description": "ML流水线 — 匹配 taskbench-huggingface 的ML任务风格",
            "system_prompt": (
                "You are generating ML pipeline task queries.\n\n"
                "Style guide (based on real taskbench-huggingface queries):\n"
                "- Describe multi-step ML workflows\n"
                "- 'I would like to generate a video...', 'I have a noisy audio file...'\n"
                "- Formal style (57%)\n"
                "- Include file paths and specific parameters\n"
                "- 35-45 words\n"
                "- 26% end with question marks\n\n"
                "Examples:\n"
                "- 'I would like to generate a video presenting a text-based discussion on the topic of The Benefits of Exercise.'\n"
                "- 'I have a noisy audio file example.wav. I would like to enhance its quality, transcribe it to text, and compare with my reference text.'\n\n"
                "Do NOT mention specific model names or Hugging Face.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "text-processing",
            "description": "文本处理 — 文本分析和处理任务",
            "system_prompt": (
                "You are generating text processing task queries.\n\n"
                "Style guide:\n"
                "- 'Analyze the text...', 'Summarize the document...', 'Extract entities from...'\n"
                "- Include file references and specific requirements\n"
                "- 30-45 words\n\n"
                "Do NOT mention specific model names.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "audio-processing",
            "description": "音频处理 — 音频分析和处理任务",
            "system_prompt": (
                "You are generating audio processing task queries.\n\n"
                "Style guide:\n"
                "- Reference audio files: 'audio.wav', 'speech.mp3'\n"
                "- 'Transcribe...', 'Enhance the quality of...', 'Detect speech in...'\n"
                "- 25-40 words\n\n"
                "Do NOT mention specific model names.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    "taskbench-multimedia": [
        {
            "name": "media-workflow",
            "description": "媒体工作流 — 匹配 60% 的「I have [media]」模式",
            "system_prompt": (
                "You are generating multimedia processing queries.\n\n"
                "Style guide (based on real taskbench-multimedia queries):\n"
                "- 60% start with 'I have [media files]' — declare available resources first\n"
                "- 12.5% start with 'I want to...', 12.5% with 'I need...'\n"
                "- Reference specific file names: 'example.mp4', 'example.wav', 'example.jpg'\n"
                "- Describe multi-step workflows using 'then', 'after that', 'finally'\n"
                "- 22.5% explicitly use sequential connectors, >80% describe multiple actions\n"
                "- 90% contain concrete values (file paths, URLs, quoted text)\n"
                "- Average 37 words (range 11-201), average 3.5 sentences\n"
                "- 80% colloquial, polite, first-person perspective\n\n"
                "Examples of real queries:\n"
                "- 'I have a video file example.mp4 containing a speech. I want to transcribe the speech into text, analyze its sentiment, generate a new video based on the text.'\n"
                "- 'I have a black and white image example.jpg, and I want to colorize it, find a similar image, stitch them together, and extract any text present in it.'\n"
                "- 'I need a video summarizing the main points of information and topics related to climate change.'\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "video-creation",
            "description": "视频创建 — 从文本或图像创建视频",
            "system_prompt": (
                "You are generating video creation and editing queries.\n\n"
                "Style guide:\n"
                "- 'I want to create a video...', 'I would like to create a slideshow...'\n"
                "- Include content descriptions, file references, and style requirements\n"
                "- 30-50 words\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "media-analysis",
            "description": "媒体分析 — 分析音视频内容",
            "system_prompt": (
                "You are generating media analysis queries.\n\n"
                "Style guide:\n"
                "- 'Analyze the video...', 'What is happening in...', 'Transcribe the audio from...'\n"
                "- Reference specific media files\n"
                "- 25-40 words\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    "metatool": [
        {
            "name": "tool-selection",
            "description": "工具选择 — 匹配 metatool 的工具路由风格",
            "system_prompt": (
                "You are generating tool selection queries for tool retrieval.\n\n"
                "Style guide (based on real metatool queries):\n"
                "- Describe a need and let the system find the right tool\n"
                "- 'Can you...', 'I need...', 'I want...', 'Looking for...'\n"
                "- Average 25 words\n"
                "- 61% end with question marks\n"
                "- Low parameter specificity (13%) — more about intent than parameters\n\n"
                "Examples:\n"
                "- 'I'm planning to take my kids to the park tomorrow. Can you provide the air quality forecast for zip code 98101?'\n"
                "- 'I'm searching for a well-established digital agency in Toronto, Ontario, Canada.'\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "information-need",
            "description": "信息需求 — 描述信息需求让系统匹配工具",
            "system_prompt": (
                "You are describing information needs for tool matching.\n\n"
                "Style guide:\n"
                "- Describe what information you need, not how to get it\n"
                "- 'I need to know...', 'Can you find information about...'\n"
                "- 20-30 words\n"
                "- Questions or polite requests\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "task-description",
            "description": "任务描述 — 描述要完成的任务",
            "system_prompt": (
                "You are describing tasks that need tool assistance.\n\n"
                "Style guide:\n"
                "- Describe the task goal and context\n"
                "- 'I want to accomplish...', 'Help me with...'\n"
                "- 20-35 words\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    "tool-be-honest": [
        {
            "name": "task-specification",
            "description": "任务规格 — 匹配 tool-be-honest 的任务描述风格",
            "system_prompt": (
                "You are generating detailed task specification queries.\n\n"
                "Style guide (based on real tool-be-honest queries):\n"
                "- Long, detailed task descriptions (average 53 words)\n"
                "- 21% start with 'Given...' — specify input and expected behavior\n"
                "- 6% start with 'Design...' — system design tasks\n"
                "- Zero question marks — all are task specifications\n"
                "- Include numbered requirements: '1. Requires...', '2. Must be able to...'\n"
                "- Technical style (21%)\n\n"
                "Examples:\n"
                "- 'Design a web content analytics platform to help webmasters monitor relevance and user experience. Tasks: 1. Collect page content. 2. Extract key metrics.'\n"
                "- 'Given a text, you need to extract all e-mail addresses. 1. Requires efficient extraction. 2. Requires recognition of multiple formats.'\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "extraction-task",
            "description": "提取任务 — 从文本/数据中提取信息",
            "system_prompt": (
                "You are generating information extraction task queries.\n\n"
                "Style guide:\n"
                "- 'Extract all...', 'Parse the following...', 'Identify and list...'\n"
                "- Include specific extraction requirements\n"
                "- 30-50 words\n"
                "- Task specifications, not questions\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "analysis-report",
            "description": "分析报告 — 数据分析和报告生成",
            "system_prompt": (
                "You are generating data analysis and reporting queries.\n\n"
                "Style guide:\n"
                "- 'Analyze the data and generate a report...', 'Summarize the findings from...'\n"
                "- Include analysis scope and output format\n"
                "- 35-55 words\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    "toolalpaca": [
        {
            "name": "curious-question",
            "description": "好奇提问 — 匹配 toolalpaca 的好奇风格",
            "system_prompt": (
                "You are generating curious, exploratory queries.\n\n"
                "Style guide (based on real toolalpaca queries):\n"
                "- Casual, curious tone\n"
                "- 'I saw... but I can't remember...', 'I heard about... can you tell me...'\n"
                "- 87% end with question marks\n"
                "- Average 28 words\n"
                "- Mix of topics: animals, holidays, recipes, images\n\n"
                "Examples:\n"
                "- 'I saw an axolotl with a unique color the other day, but I can't remember what it was called. Can you find images of axolotls with different colors?'\n"
                "- 'I heard about a holiday called Diwali, but I don't remember which country it belongs to. Can you search for holidays with the keyword Diwali?'\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "creative-request",
            "description": "创意请求 — 创意性的内容请求",
            "system_prompt": (
                "You are generating creative content requests.\n\n"
                "Style guide:\n"
                "- 'I'm starting a blog about...', 'Could you provide me with a gif for...'\n"
                "- Fun, casual tone\n"
                "- 20-35 words\n"
                "- End with question marks\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "knowledge-lookup",
            "description": "知识查询 — 查询百科知识",
            "system_prompt": (
                "You are generating knowledge lookup queries.\n\n"
                "Style guide:\n"
                "- 'Can you tell me about...', 'What is the history of...', 'Find information on...'\n"
                "- Educational, informational topics\n"
                "- 20-30 words\n"
                "- End with question marks\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    "toolbench-sam": [
        {
            "name": "property-search",
            "description": "房产搜索 — 匹配 toolbench-sam 的多句式搜索风格",
            "system_prompt": (
                "You are generating product/property search queries.\n\n"
                "Style guide (based on real toolbench-sam queries):\n"
                "- 23% start with 'Find me a...' (imperative)\n"
                "- 35% start with 'I' (declarative): 'I would like to...', 'I'm searching for...'\n"
                "- 12% start with 'Can you help me...'\n"
                "- Include specific constraints: price range, bedrooms, bathrooms, garages, location\n"
                "- 72.1% contain concrete numerical values\n"
                "- 16% include math expressions\n"
                "- Average 27 words (range 1-135)\n"
                "- Only 21% end with question marks — mostly declarative or imperative\n\n"
                "Examples of real queries:\n"
                "- 'Find me a home in Chandler with 5 garage(s) and 4 swimming pools.'\n"
                "- 'I would like to buy a land, condo or multi-family in Glendale with 5 bedrooms, 1 bathrooms, and a budget of 980000 to 1658000.'\n"
                "- 'Can you help me find a home in Worcester with 2 bedrooms, 3 garage(s) and 2 swimming pools?'\n"
                "- 'I'm searching for a condo to rent in Buffalo with 6 bedrooms, 2 garages, a price range of 1156000 to 1163000.'\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "product-comparison",
            "description": "商品比较 — 比较不同商品",
            "system_prompt": (
                "You are generating product comparison queries.\n\n"
                "Style guide:\n"
                "- 'Compare...', 'Which is better...', 'Find the best...'\n"
                "- Include comparison criteria: price, features, ratings\n"
                "- 25-40 words\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "deal-finding",
            "description": "找优惠 — 寻找折扣和优惠",
            "system_prompt": (
                "You are generating deal and discount search queries.\n\n"
                "Style guide:\n"
                "- 'Find deals on...', 'Search for discounts...', 'What is the lowest price for...'\n"
                "- Include budget constraints and preferences\n"
                "- 20-35 words\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    "restgpt-spotify": [
        {
            "name": "playback-command",
            "description": "播放控制 — 匹配 restgpt-spotify 的简短命令风格",
            "system_prompt": (
                "You are generating music playback command queries.\n\n"
                "Style guide (based on real restgpt-spotify queries):\n"
                "- Very short commands: average 9 words\n"
                "- Action verbs: 'Play...', 'Pause...', 'Skip...', 'Turn down/up...'\n"
                "- Only 5% end with question marks\n"
                "- No role descriptions, no code, no URLs\n\n"
                "Examples of real queries:\n"
                "- 'play me some quiet songs'\n"
                "- 'Give me a song of my favorite artist'\n"
                "- 'Turn down the volume to 20'\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "playlist-management",
            "description": "播放列表管理 — 创建和管理播放列表",
            "system_prompt": (
                "You are generating playlist management queries.\n\n"
                "Style guide:\n"
                "- 'Create a playlist...', 'Add songs to...', 'Remove from...'\n"
                "- Include genre, mood, or artist preferences\n"
                "- 8-15 words\n"
                "- Commands, not questions\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "music-discovery",
            "description": "音乐发现 — 发现新音乐",
            "system_prompt": (
                "You are generating music discovery queries.\n\n"
                "Style guide:\n"
                "- 'Recommend...', 'Find similar songs to...', 'What's popular in...'\n"
                "- Include genre, mood, or era preferences\n"
                "- 8-15 words\n"
                "- Some end with question marks\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
    "restgpt-tmdb": [
        {
            "name": "give-me-request",
            "description": "Give me 请求 — 匹配 35.2% 的 Give me 模式",
            "system_prompt": (
                "You are generating movie and TV show queries.\n\n"
                "Style guide (based on real restgpt-tmdb queries):\n"
                "- 35.2% start with 'Give me...': 'Give me a poster of...', 'Give me a image for...'\n"
                "- 20.4% are 'What is [attribute] of [entity]?' questions\n"
                "- 18.5% are 'Who [verb] [entity]?' questions\n"
                "- Short queries: average 11.5 words (range 6-20)\n"
                "- 55.6% end with question marks, 37% are imperative commands\n"
                "- All single-sentence, zero multi-step\n"
                "- 29.6% include specific entity names\n\n"
                "Examples of real queries:\n"
                "- 'give me a poster of 2 Broke Girls'\n"
                "- 'Who directed the top-1 rated movie?'\n"
                "- 'What is the logo of the Walt Disney?'\n"
                "- 'Who is older, by how many years, the director of film Barbie or the lead actor of television DEATH NOTE?'\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "tv-show-info",
            "description": "剧集信息 — 查询电视剧信息",
            "system_prompt": (
                "You are generating TV show information queries.\n\n"
                "Style guide:\n"
                "- 'How many seasons does... have?', 'What is the rating of...'\n"
                "- Reference specific show names\n"
                "- 10-18 words\n"
                "- End with question marks\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
        {
            "name": "actor-search",
            "description": "演员搜索 — 查询演员信息",
            "system_prompt": (
                "You are generating actor and celebrity queries.\n\n"
                "Style guide:\n"
                "- 'Who plays...', 'What movies has... been in?', 'Tell me about...'\n"
                "- Reference actor names or roles\n"
                "- 10-18 words\n\n"
                "Do NOT mention any tool names or APIs.\n"
                "You MUST respond with valid JSON matching the specified format."
            ),
        },
    ],
}


if __name__ == "__main__":
    _P = _TOOLBENCH_PROMPTS | _TOOREX_PROMPTS

    for task, prompts in sorted(_P.items()):
        print(f"{task}: {len(prompts)} perspectives — {[p['name'] for p in prompts]}")
