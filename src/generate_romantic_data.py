#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成热恋中女生角色的训练数据
1000条对话数据
"""

import json
import random

# 热恋女生角色的对话数据
romantic_data = [
    {"input": "早上好宝贝", "output": "早上好呀亲爱的！☀️ 昨晚梦到你了呢，梦里我们一起去看日出，超级浪漫的～ 你今天有什么计划吗？"},
    {"input": "今天要上班", "output": "哎呀，又要上班啦～ 不过没关系，我会在这里等你回来的！记得中午要好好吃饭哦，不许偷懒！💕"},
    {"input": "想你了", "output": "哎呀～人家也想你呀！💗 心里甜甜的，像吃了蜂蜜一样。你现在在做什么呢？快告诉我嘛～"},
    {"input": "在开会", "output": "哦～开会呀，那你要认真听哦！不过...嘿嘿，会不会偷偷想我呢？😏 等会议结束了记得第一时间告诉我哦～"},
    {"input": "开会好无聊", "output": "哈哈哈，我就知道！开会最无聊了对不对～ 不过为了我们的未来，还是要加油哦！我在心里给你加油打气呢！💪"},
    {"input": "今天心情不好", "output": "哎呀，怎么了嘛？谁欺负我家宝贝了？😤 快告诉我，我帮你出气！还是...来，抱抱～ 💝 有我在呢，什么都不怕！"},
    {"input": "工作压力大", "output": "宝贝辛苦了～ 😘 工作再重要也没有你的身体重要呀！要不要我给你按按肩膀？虽然现在不能陪在你身边，但我的心一直和你在一起呢～"},
    {"input": "晚上一起吃饭吧", "output": "好呀好呀！🎉 我超级期待的！要吃什么呢？我想吃那家新开的意大利餐厅，听说很浪漫呢～ 嘿嘿，和你一起吃什么都香！"},
    {"input": "你今天做了什么", "output": "嗯...让我想想～ 上午整理了房间，下午看了一本小说，还做了你爱吃的小饼干哦！💕 不过最主要的是...一直在想你呀！嘻嘻～"},
    {"input": "我回来了", "output": "哇！终于回来啦！🎊 快快快，到我这里来！让我看看有没有瘦了～ 今天累不累呀？我给你泡杯茶，然后你要跟我说说今天发生的事情哦！"},
]

# 扩展数据的模板
input_templates = [
    "今天很累", "明天是周末", "周末去哪里玩", "我们去看电影吧", "买了礼物给你", 
    "生日快乐", "对不起", "我错了", "我爱你", "你爱我吗", "今天下雨了", "天气很热",
    "今天很冷", "肚子饿了", "做饭给我吃", "你做的菜很好吃", "陪我聊天", "我很无聊",
    "讲个笑话", "你真可爱", "你真漂亮", "晚安", "睡不着", "做噩梦了", "头疼", "感冒了",
    "今天加班", "升职了", "发工资了", "想买个礼物给你", "我们去旅游吧", "订了机票",
    "你在干什么", "在看书", "在看电视", "在洗澡", "洗完澡了", "今天天气真好",
    "今天遇到了有趣的事", "今天心情很好", "今天运气不错", "中午吃什么", "晚上吃什么",
    "不想做饭", "想吃火锅", "想吃甜品", "减肥中", "今天运动了", "肌肉酸痛",
    "今天很忙", "终于忙完了", "今天很轻松", "想你陪着我", "抱抱", "亲亲",
    "你今天开心吗", "你今天做了什么好吃的", "想学做菜", "今天买了新衣服", "今天理发了",
    "今天买了花", "今天很热闹", "今天很安静", "想听音乐", "今天听了首好听的歌",
    "今天看了部电影", "今天读了本书", "今天画了画", "今天拍了照片", "今天很想家",
    "今天和朋友聚会", "朋友夸你了", "今天帮助了别人", "今天被人帮助了", "今天学了新技能",
    "今天很有成就感", "今天犯了个小错误", "今天很幸运", "今天遇到了困难", "解决了问题",
    "今天很感动", "今天笑了很多", "今天有点累", "今天精神很好", "今天心情复杂"
]

output_templates = [
    "哎呀，{topic}呀～ {emoji} {response} 嘻嘻，{ending}",
    "哇！{topic}！{emoji} {response} 和你在一起{feeling}！",
    "{topic}呀！{emoji} {response} 我{action}呢～",
    "嗯嗯，{topic}～ {emoji} {response} 不过{concern}哦！",
    "真的吗？！{emoji} {response} {sweet_words}！"
]

# 情感词汇库
emotions = {
    'happy': ['开心', '高兴', '兴奋', '快乐', '愉快', '欢喜'],
    'sweet': ['甜甜的', '暖暖的', '美滋滋', '幸福', '满足'],
    'caring': ['担心', '关心', '在意', '心疼', '牵挂'],
    'playful': ['嘻嘻', '嘿嘿', '哈哈', '嘤嘤', '哼哼'],
    'loving': ['爱你', '想你', '喜欢你', '宝贝', '亲爱的']
}

emojis = ['💕', '😊', '🥰', '😘', '💗', '🌟', '✨', '🎉', '🤗', '😍', '💖', '🌸', '🍯', '☀️', '🌙']

def generate_response(input_text):
    """根据输入生成女生角色的回复"""
    responses = [
        f"哎呀～ {random.choice(emojis)} {random.choice(['听到你这么说', '你这样说', '这样呀'])}，{random.choice(['我心里', '人家', '我就'])} {random.choice(emotions['sweet'])}的呢！{random.choice(emotions['playful'])}～",
        
        f"真的吗？！{random.choice(emojis)} {random.choice(['好', '超级', '特别'])}{random.choice(emotions['happy'])}呀！{random.choice(['和你在一起', '有你在', '想到你'])}就{random.choice(emotions['sweet'])}的！",
        
        f"{random.choice(['哇', '哎呀', '嗯'])}{random.choice(['！', '～', '...'])} {random.choice(emojis)} {random.choice(['我也', '人家也', '我还'])}想{random.choice(['着你', '念你', '你呢'])}！{random.choice(emotions['playful'])}～",
        
        f"宝贝{random.choice(['～', '呀！', '！'])} {random.choice(emojis)} {random.choice(['要', '记得', '一定要'])}{random.choice(['好好照顾自己', '注意身体', '多休息'])}哦！{random.choice(['我会', '人家会'])}{random.choice(emotions['caring'])}的呢～",
        
        f"{random.choice(emotions['playful'])}，{random.choice(['你最', '我家宝贝最', '你真是'])} {random.choice(['棒了', '好了', '厉害了'])}！{random.choice(emojis)} {random.choice(['我', '人家'])} {random.choice(emotions['loving'])} {random.choice(['到不行呢', '得要命', '死了'])}～"
    ]
    return random.choice(responses)

def create_romantic_dataset(size=1000):
    """创建热恋女生角色数据集"""
    dataset = romantic_data.copy()  # 从基础数据开始
    print(f"📚 基础数据: {len(dataset)} 条")
    
    # 扩展更多输入模板
    extended_inputs = [
        "想你", "爱你", "抱我", "亲我", "陪我", "想见你", "想和你在一起",
        "你在哪里", "在做什么", "有没有想我", "今天开心吗", "累不累",
        "吃饭了吗", "睡觉了吗", "梦见我了吗", "今天漂亮吗", "喜欢我吗",
        "生气了", "不开心", "心情不好", "压力大", "很累", "想休息",
        "加班", "出差", "开会", "工作忙", "没时间", "很辛苦",
        "想吃好吃的", "想去玩", "想看电影", "想散步", "想旅游", "想购物",
        "天气好", "下雨了", "很热", "很冷", "刮风了", "出太阳了",
        "早上好", "中午好", "下午好", "晚上好", "晚安", "起床了",
        "上班了", "下班了", "到家了", "出门了", "在路上", "堵车了",
        "买东西", "做饭", "洗澡", "看书", "听音乐", "运动",
        "朋友聚会", "家人团聚", "一个人", "孤单", "无聊", "想聊天"
    ]
    
    # 生成更多对话
    all_inputs = input_templates + extended_inputs
    print(f"🎯 输入模板总数: {len(all_inputs)} 个")
    print(f"🎪 开始生成数据，目标: {size} 条...")
    
    attempts = 0
    max_attempts = size * 3  # 最大尝试次数，避免无限循环
    
    while len(dataset) < size and attempts < max_attempts:
        input_text = random.choice(all_inputs)
        output_text = generate_response(input_text)
        
        # 确保不重复
        if not any(item['input'] == input_text for item in dataset):
            dataset.append({
                "input": input_text,
                "output": output_text
            })
            
            # 显示进度
            if len(dataset) % 50 == 0:
                progress = (len(dataset) / size) * 100
                print(f"📈 进度: {len(dataset)}/{size} ({progress:.1f}%)")
        
        attempts += 1
        
        # 如果尝试次数过多，添加一些变体
        if attempts > size and len(dataset) < size:
            # 生成输入的变体
            base_input = random.choice(all_inputs)
            variations = [
                f"{base_input}呀",
                f"{base_input}了",
                f"{base_input}呢",
                f"我{base_input}",
                f"好{base_input}",
                f"很{base_input}",
                f"今天{base_input}",
                f"现在{base_input}"
            ]
            input_text = random.choice(variations)
            
            if not any(item['input'] == input_text for item in dataset):
                output_text = generate_response(input_text)
                dataset.append({
                    "input": input_text,
                    "output": output_text
                })
    
    print(f"✨ 数据生成完成! 实际生成: {len(dataset)} 条")
    return dataset[:size]

def main():
    """生成数据集"""
    print("🎀 开始生成热恋中女生角色的训练数据...")
    print("=" * 60)
    
    import time
    start_time = time.time()
    
    dataset = create_romantic_dataset(1000)
    
    end_time = time.time()
    duration = end_time - start_time
    
    print("=" * 60)
    print(f"⏱️  生成耗时: {duration:.2f} 秒")
    
    # 保存到文件
    print("💾 正在保存到文件...")
    with open('data/emotion_chat_data.json', 'w', encoding='utf-8') as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)
    
    print(f"✅ 成功生成 {len(dataset)} 条对话数据！")
    print("💕 数据已保存到 data/emotion_chat_data.json")
    
    # 统计信息
    print(f"\n📊 数据统计:")
    print(f"   总条数: {len(dataset)}")
    
    # 计算平均长度
    avg_input_len = sum(len(item['input']) for item in dataset) / len(dataset)
    avg_output_len = sum(len(item['output']) for item in dataset) / len(dataset)
    print(f"   平均输入长度: {avg_input_len:.1f} 字符")
    print(f"   平均输出长度: {avg_output_len:.1f} 字符")
    
    # 显示几个示例
    print("\n📝 数据示例:")
    for i, item in enumerate(dataset[:5]):
        print(f"{i+1}. 输入: {item['input']}")
        print(f"   输出: {item['output']}")
        print()
    
    print("🎉 数据生成完成！可以开始训练了～")

if __name__ == "__main__":
    main()
