#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
world-lit-nanochat Phase 2 清洗、去重与三层打标管线

功能：
1. 正文抽取与去噪（EPUB / TXT / MD）
   - 自动按章节标题正则跳过非正文卷（导读/译者序/前言/后记/年谱/附录等）
   - 清理残留尾注（[1]、① 等）、电子书网站广告行、页码与多余空行
   - 统一 t2s 简体化检查（优先 OpenCC，缺失时使用内置常见繁简映射表兜底）
   - 全角/半角中文引号与破折号规范化
2. 精确哈希 + 纯 Python MinHash 近似去重（输出去重拦截明细日志）
3. 三层控制标签自动注入：
   - `<|主风味|><|作家名|>`（`_群星` 统一标为 `<|群星|>`）
   - 按自然段落切分 600~1,200 字完整叙事块，按中文引号（“...”）字符占比打微标签：
     > 40% → `<|对白|>` | < 10% → `<|描写|>` | 其余 → `<|叙事|>`
4. 可配置均衡配比模块（封顶降采样 + 高辨识度小体量名家温和上采样）
5. 双模式：`--dry-run`（试跑验货输出报告与 25 条盲抽样例）与 `--full`（正式产出 JSONL）
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import random
import re
import sys
import time
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "raw"
WORK_DIR = ROOT / ".work"

# 严格约束：所有缓存与临时目录留在 .work/
os.environ.setdefault("TMP", str(WORK_DIR / "tmp"))
os.environ.setdefault("TEMP", str(WORK_DIR / "tmp"))
(WORK_DIR / "tmp").mkdir(parents=True, exist_ok=True)

SUPPORTED_EXTS = {".txt", ".md", ".epub"}

# 尝试加载 OpenCC 纯文本词表（零依赖完整 t2s）；优先 .work/opencc/，缺失时再尝试 opencc 库或内置字典兜底
OPENCC_DIR = WORK_DIR / "opencc"
_OPENCC_CHAR_TRANS: Optional[Dict[int, str]] = None
_OPENCC_PHRASE_RE: Optional[re.Pattern] = None
_OPENCC_PHRASE_MAP: Dict[str, str] = {}
_OPENCC_T2S = None

def _load_opencc_dict_pair(dict_dir: Path) -> Tuple[Optional[Dict[int, str]], Optional[re.Pattern], Dict[str, str]]:
    char_file = dict_dir / "TSCharacters.txt"
    phrase_file = dict_dir / "TSPhrases.txt"
    if not (char_file.exists() and phrase_file.exists()):
        return None, None, {}
    char_map: Dict[str, str] = {}
    for raw_line in char_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "\t" not in line:
            continue
        k, v = line.split("\t", 1)
        simp = v.split()[0]
        if k and simp and k != simp:
            char_map[k] = simp
    phrase_map: Dict[str, str] = {}
    for raw_line in phrase_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "\t" not in line:
            continue
        k, v = line.split("\t", 1)
        simp = v.split()[0]
        if k and simp and k != simp:
            phrase_map[k] = simp
    phrase_re = None
    if phrase_map:
        keys = sorted(phrase_map.keys(), key=len, reverse=True)
        phrase_re = re.compile("|".join(re.escape(k) for k in keys))
    return str.maketrans(char_map), phrase_re, phrase_map

_OPENCC_CHAR_TRANS, _OPENCC_PHRASE_RE, _OPENCC_PHRASE_MAP = _load_opencc_dict_pair(OPENCC_DIR)
if _OPENCC_CHAR_TRANS is not None:
    T2S_ENGINE = f"pure_python_opencc(TSCharacters+TSPhrases:{len(_OPENCC_CHAR_TRANS)}c+{len(_OPENCC_PHRASE_MAP)}p)"
else:
    try:
        from opencc import OpenCC  # type: ignore
        _OPENCC_T2S = OpenCC("t2s")
        T2S_ENGINE = "opencc(t2s)"
    except Exception:
        _OPENCC_T2S = None
        T2S_ENGINE = "builtin_table(no_opencc_in_venv)"

# 内置高频繁体→简体映射（仅在无 OpenCC 环境下用于检出与轻度规范化）
_TRAD_TO_SIMP_PAIRS = (
    "萬與專業叢東絲丟兩嚴喪個豐臨為麗舉麼義烏樂喬習鄉書買亂爭於虧雲亞產親億僅從侖倉儀們價眾優夥會傘偉傳傷倫偽體餘佛作傭偵側僑傾償兒克黨蘭關興養獸冩內岡冊寫軍農馮況凍淨涼減幾鳳憑凱擊函鑿劉則剛創刪別剄劑副劍劇勸辦務動勵勁勞勢勳區醫華協單賣盧衛卻捲廠廳歷厲壓厭厙縣參雙發變敘疊葉號吃司嘆嚇呂嗎哢聽啟吳囅咼響啞嗶噥喲噲國圖圓聖坫塊壇塢墳墜墮墨墾壁壓力壯壽夠夢夥夾奪奮獎妝婦媽媼嬰寧寶實寵審寬賓寢對尋導尷屆屍屬屢歲豈岡嵐島嶽峽嶴嶺幣帥師帳簾幫幹幾廳廈廁廢廣廳開異棄張彌彎強彈歸當錄徹徑禦復徴態總懸慶憂憐憑憲憶應懷懶懂戧戰戲戶執擴掃揚擾撫搶護報擔擬擁擇擊撐據擠擲擺擾斷於昇時晝顯晉曉暈暉暢暫書會朧東極槍樣構標樂樓樞樸樹機橋檢檔歐歎殘毆殺殼毀畢氣氫氬匯漢污湯溝沒淺測濟湧漁滿濫漸潔潛潮濕澤燈燦營燭爍爛愛爺牽特猶獨獄獸獻獵環現電異畫疇疊療癡癢發皸盡監盤蓋盜省眾著睛矚確礙禮社祕離種穩穀窮竊立競筆築籌簡簽籤籍類糧系約級紀紛紙紋紡細練組終經結繞繪給絕統繼續綠維網綜緊線總編織縮繁繳纖羇義習聯聽肅腸膚腦臉臟臥臨興舉艙艦節藥莊華萬葉著蒙蓋薩藏蘇蘋處虛蟲術衝裝裏補複製襲見規覺覽觀角解觸言訂計訊託訓記設許訟訪評詞譯試詩話該詳語誤說誰課論諸講謝謹證識譽讀變讓貝負貢財貧貨販貪貫責貴買貸費貿賀資賠賞賢賣賤賦質賺購贏趕趙跡轉輪軟輕載較輔輩輝辦辭辯達遷還這進遠違連週運過道達遙遜遞適遭選遺鄭鄰醫釋針釣鋼錢錄錦錯鍋鍛鍵鎮鎖鏡長門閃閉開閒間閘閱隊陽陰陣階際陸陳險隨隱雜離難雨電需震雲霧靈靜響音頁頂項順須預頓領頭頻顆題顏額風飛飯飲飾飽餅養餐餓餘館馬驅駁驗騎騷驚體高鬥魚魯鮮鳥鳴麗黃齊齒龍龜"
)
# 改为精确的常见一对一繁体字字典，避免索引错位风险
TRAD_MAP: Dict[str, str] = {
    "萬": "万", "與": "与", "專": "专", "業": "业", "叢": "丛", "東": "东", "絲": "丝",
    "丟": "丢", "兩": "两", "嚴": "严", "喪": "丧", "個": "个", "豐": "丰", "臨": "临",
    "為": "为", "麗": "丽", "舉": "举", "麼": "么", "義": "义", "烏": "乌", "樂": "乐",
    "喬": "乔", "習": "习", "鄉": "乡", "書": "书", "買": "买", "亂": "乱", "爭": "争",
    "虧": "亏", "雲": "云", "亞": "亚", "產": "产", "親": "亲", "億": "亿", "僅": "仅",
    "從": "从", "倫": "伦", "倉": "仓", "儀": "仪", "們": "们", "價": "价", "眾": "众",
    "優": "优", "會": "会", "傘": "伞", "偉": "伟", "傳": "传", "傷": "伤", "偽": "伪",
    "體": "体", "餘": "余", "傭": "佣", "偵": "侦", "側": "侧", "僑": "侨", "傾": "倾",
    "償": "偿", "兒": "儿", "黨": "党", "蘭": "兰", "關": "关", "興": "兴", "養": "养",
    "獸": "兽", "內": "内", "岡": "冈", "冊": "册", "寫": "写", "軍": "军", "農": "农",
    "馮": "冯", "況": "况", "凍": "冻", "淨": "净", "涼": "凉", "減": "减", "幾": "几",
    "鳳": "凤", "憑": "凭", "凱": "凯", "擊": "击", "劉": "刘", "則": "则", "剛": "刚",
    "創": "创", "刪": "删", "別": "别", "劑": "剂", "劍": "剑", "劇": "剧", "勸": "劝",
    "辦": "办", "務": "务", "動": "动", "勵": "励", "勁": "劲", "勞": "劳", "勢": "势",
    "勳": "勋", "區": "区", "醫": "医", "華": "华", "協": "协", "單": "单", "賣": "卖",
    "衛": "卫", "卻": "却", "捲": "卷", "廠": "厂", "廳": "厅", "歷": "历", "厲": "厉",
    "壓": "压", "厭": "厌", "縣": "县", "參": "参", "雙": "双", "發": "发", "變": "变",
    "敘": "叙", "疊": "叠", "葉": "叶", "號": "号", "嘆": "叹", "嚇": "吓", "呂": "吕",
    "嗎": "吗", "聽": "听", "啟": "启", "吳": "吴", "響": "响", "啞": "哑", "國": "国",
    "圖": "图", "圓": "圆", "聖": "圣", "塊": "块", "壇": "坛", "墳": "坟", "墜": "坠",
    "墮": "堕", "墾": "垦", "壯": "壮", "壽": "寿", "夠": "够", "夢": "梦", "夾": "夹",
    "奪": "夺", "奮": "奋", "獎": "奖", "妝": "妆", "婦": "妇", "媽": "妈", "嬰": "婴",
    "寧": "宁", "寶": "宝", "實": "实", "寵": "宠", "審": "审", "寬": "宽", "賓": "宾",
    "寢": "寝", "對": "对", "尋": "寻", "導": "导", "屆": "届", "屍": "尸", "屬": "属",
    "屢": "屡", "歲": "岁", "豈": "岂", "嵐": "岚", "島": "岛", "嶽": "岳", "峽": "峡",
    "嶺": "岭", "幣": "币", "帥": "帅", "師": "师", "帳": "帐", "簾": "帘", "幫": "帮",
    "廈": "厦", "廁": "厕", "廢": "废", "廣": "广", "開": "开", "異": "异", "棄": "弃",
    "張": "张", "彌": "弥", "彎": "弯", "強": "强", "彈": "弹", "歸": "归", "當": "当",
    "錄": "录", "徹": "彻", "徑": "径", "禦": "御", "態": "态", "總": "总", "懸": "悬",
    "慶": "庆", "憂": "忧", "憐": "怜", "憲": "宪", "憶": "忆", "應": "应", "懷": "怀",
    "懶": "懒", "戰": "战", "戲": "戏", "戶": "户", "執": "执", "擴": "扩", "掃": "扫",
    "揚": "扬", "擾": "扰", "撫": "抚", "搶": "抢", "護": "护", "報": "报", "擔": "担",
    "擬": "拟", "擁": "拥", "擇": "择", "撐": "撑", "據": "据", "擠": "挤", "擲": "掷",
    "擺": "摆", "斷": "断", "昇": "升", "時": "时", "晝": "昼", "顯": "显", "晉": "晋",
    "曉": "晓", "暈": "晕", "暢": "畅", "暫": "暂", "極": "极", "槍": "枪", "樣": "样",
    "構": "构", "標": "标", "樓": "楼", "樞": "枢", "樸": "朴", "樹": "树", "機": "机",
    "橋": "桥", "檢": "检", "檔": "档", "歐": "欧", "歎": "叹", "殘": "残", "毆": "殴",
    "殺": "杀", "殼": "壳", "毀": "毁", "畢": "毕", "氣": "气", "匯": "汇", "漢": "汉",
    "污": "污", "湯": "汤", "溝": "沟", "沒": "没", "淺": "浅", "測": "测", "濟": "济",
    "湧": "涌", "漁": "渔", "滿": "满", "濫": "滥", "漸": "渐", "潔": "洁", "潛": "潜",
    "濕": "湿", "澤": "泽", "燈": "灯", "燦": "灿", "營": "营", "燭": "烛", "爍": "烁",
    "爛": "烂", "爺": "爷", "牽": "牵", "猶": "犹", "獨": "独", "獄": "狱", "獻": "献",
    "獵": "猎", "環": "环", "現": "现", "電": "电", "畫": "画", "疇": "畴", "療": "疗",
    "癡": "痴", "癢": "痒", "盡": "尽", "監": "监", "盤": "盘", "蓋": "盖", "盜": "盗",
    "著": "著", "睛": "睛", "矚": "瞩", "確": "确", "礙": "碍", "禮": "礼", "祕": "秘",
    "離": "离", "種": "种", "穩": "稳", "穀": "谷", "窮": "穷", "竊": "窃", "競": "竞",
    "筆": "笔", "築": "筑", "籌": "筹", "簡": "简", "簽": "签", "籤": "签", "籍": "籍",
    "類": "类", "糧": "粮", "系": "系", "約": "约", "級": "级", "紀": "纪", "紛": "纷",
    "紙": "纸", "紋": "纹", "紡": "纺", "細": "细", "練": "练", "組": "组", "終": "终",
    "經": "经", "結": "结", "繞": "绕", "繪": "绘", "給": "给", "絕": "绝", "統": "统",
    "繼": "继", "續": "续", "綠": "绿", "維": "维", "網": "网", "綜": "综", "緊": "紧",
    "線": "线", "編": "编", "織": "织", "縮": "缩", "繁": "繁", "繳": "缴", "纖": "纤",
    "聯": "联", "肅": "肃", "腸": "肠", "膚": "肤", "腦": "脑", "臉": "脸", "臟": "脏",
    "臥": "卧", "艙": "舱", "艦": "舰", "節": "节", "藥": "药", "莊": "庄", "蒙": "蒙",
    "薩": "萨", "藏": "藏", "蘇": "苏", "蘋": "苹", "處": "处", "虛": "虚", "蟲": "虫",
    "術": "术", "衝": "冲", "裝": "装", "裏": "里", "補": "补", "複": "复", "製": "制",
    "襲": "袭", "見": "见", "規": "规", "覺": "觉", "覽": "览", "觀": "观", "觸": "触",
    "言": "言", "訂": "订", "計": "计", "訊": "讯", "託": "托", "訓": "训", "記": "记",
    "設": "设", "許": "许", "訟": "讼", "訪": "访", "評": "评", "詞": "词", "譯": "译",
    "試": "试", "詩": "诗", "話": "话", "該": "该", "詳": "详", "語": "语", "誤": "误",
    "說": "说", "誰": "谁", "課": "课", "論": "论", "諸": "诸", "講": "讲", "謝": "谢",
    "謹": "谨", "證": "证", "識": "识", "譽": "誉", "讀": "读", "讓": "让", "貝": "贝",
    "負": "负", "貢": "贡", "財": "财", "貧": "贫", "貨": "货", "販": "贩", "貪": "贪",
    "貫": "贯", "責": "责", "貴": "贵", "貸": "贷", "費": "费", "貿": "贸", "賀": "贺",
    "資": "资", "賠": "赔", "賞": "赏", "賢": "贤", "賤": "贱", "賦": "赋", "質": "质",
    "賺": "赚", "購": "购", "贏": "赢", "趕": "赶", "趙": "赵", "跡": "迹", "轉": "转",
    "輪": "轮", "軟": "软", "輕": "轻", "載": "载", "較": "较", "輔": "辅", "輩": "辈",
    "輝": "辉", "辭": "辞", "辯": "辩", "達": "达", "遷": "迁", "還": "还", "這": "这",
    "進": "进", "遠": "远", "違": "违", "連": "连", "週": "周", "運": "运", "過": "过",
    "遙": "遥", "遜": "逊", "遞": "递", "適": "适", "遭": "遭", "選": "选", "遺": "遗",
    "鄭": "郑", "鄰": "邻", "釋": "释", "針": "针", "釣": "钓", "鋼": "钢", "錢": "钱",
    "錦": "锦", "錯": "错", "鍋": "锅", "鍛": "锻", "鍵": "键", "鎮": "镇", "鎖": "锁",
    "鏡": "镜", "長": "长", "門": "门", "閃": "闪", "閉": "闭", "閒": "闲", "間": "间",
    "閘": "闸", "閱": "阅", "隊": "队", "陽": "阳", "陰": "阴", "陣": "阵", "階": "阶",
    "際": "际", "陸": "陆", "陳": "陈", "險": "险", "隨": "随", "隱": "隐", "雜": "杂",
    "難": "难", "霧": "雾", "靈": "灵", "靜": "静", "頁": "页", "頂": "顶", "項": "项",
    "順": "顺", "須": "须", "預": "预", "頓": "顿", "領": "领", "頭": "头", "頻": "频",
    "顆": "颗", "題": "题", "顏": "颜", "額": "额", "風": "风", "飛": "飞", "飯": "饭",
    "飲": "饮", "飾": "饰", "飽": "饱", "餅": "饼", "餓": "饿", "館": "馆", "馬": "马",
    "驅": "驱", "駁": "驳", "驗": "验", "騎": "骑", "騷": "骚", "驚": "惊", "鬥": "斗",
    "魚": "鱼", "魯": "鲁", "鮮": "鲜", "鳥": "鸟", "鳴": "鸣", "黃": "黄", "齊": "齐",
    "齒": "齿", "龍": "龙", "龜": "龟",
}
_TRAD_TRANS = str.maketrans(TRAD_MAP)
_RE_TRAD_HIT = re.compile("[" + "".join(k for k in TRAD_MAP if TRAD_MAP[k] != k) + "]")

RE_HAN = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
RE_SCRIPT_STYLE = re.compile(r"<(script|style|head|title|svg)[^>]*>.*?</\1>", re.S | re.I)
RE_BLOCK_TAG = re.compile(r"</?(p|div|br|h[1-6]|li|tr|blockquote|section|article)[^>]*>", re.I)
RE_TAG = re.compile(r"<[^>]+>")
RE_GARBLED = re.compile(r"[\ufffd\u0000-\u0008\u000b\u000c\u000e-\u001f\ue000-\uf8ff]")

# 非正文卷 / 章节标题拦截正则（用户明确要求 + 常见出版物前后辅文）
NON_BODY_TITLE_KW = (
    r"导读|译者序|前言|后记|年谱|年表|附录|参考文献|译注|版权信息|版权申明|版权声明|作者简介|出版说明"
    r"|版权页|内容简介|图书在版编目|CIP数据|编者按|译序|代序|总序|再版序|新版序|中文版序言|中文版序|推荐序|自序|序言"
    r"|致谢|校后记|修订后记|编后记|生平年表|总目录|目录|解说|访谈纪要|Digital\s*Lab"
)
RE_NON_BODY_HEADING = re.compile(
    rf"^(?:[第卷篇部册章\d一二三四五六七八九十百零\s·—\-：:（）()【】\[\]《》\u4e00-\u9fff]{{0,18}})"
    rf"(?P<kw>{NON_BODY_TITLE_KW})"
    rf"(?:[（(][^）)]*[）)]|[\s·—\-：:、].{{0,12}}|简介)?$",
    re.I,
)

# 古籍段首数字粘连（如 106桓玄），避开常见现代日期/量词单位
RE_LEADING_NUM_GLUE = re.compile(
    r"^\d{1,4}(?=[\u4e00-\u9fff])(?!(?:\d{0,3}(?:年|月|日|时|分|秒|世纪|年代|周|天|岁|倍|万|亿|千|百|十|个|只|条|位|名|人|米|厘|毫|公|里|丈|尺|寸|斤|两|克|吨|元|角|块|毛|号|页|章|节|回|卷|集|部|篇|句|行|字|度|成|折|级|等|层|代|点|刻|场|次|遍|起|间|座|辆|架|艘|发|把|件|套|双|对|副|张|幅|棵|朵|株|颗|粒|片|杯|碗|盘|瓶|盒|箱|袋|包|束|根|枝|排|种|类|样|款|项|股|笔|桩|阵|番|轮|局)))"
)

# 单行孤立人物生平译注（如：人名（1809-1897），……外交官。）
RE_BIO_FOOTNOTE = re.compile(
    r"^[\u4e00-\u9fff·•・A-Za-z\s\-]{1,28}[（(]\s*(?:约?\d{3,4}\s*[-—–~～]\s*(?:\d{3,4}|今|\?)|\?\s*[-—–~～]\s*\d{3,4})\s*[）)][，,、：:]?.{0,220}"
    r"(?:外交官|作家|诗人|画家|雕塑家|作曲家|音乐家|指挥家|哲学家|思想家|政治家|军事家|历史学家|学者|教授|科学家|物理学家|化学家|生物学家|数学家|天文学家|医生|律师|演员|导演|剧作家|小说家|批评家|评论家|翻译家|编辑|记者|出版家|建筑师|工程师|发明家|探险家|传教士|神学家|主教|教皇|国王|女王|皇帝|皇后|王子|公主|公爵|伯爵|男爵|总统|总理|首相|大臣|将军|元帅|革命家|社会活动家|实业家|银行家|经济学家|社会学家|心理学家|人类学家|语言学家|考古学家|博物学家|艺术史家|文学史家|活动家|爵士|院士)[。.]?$"
)

# 切片首行孤立的纯章节标题行 / 孤立纯数字或中文序号行（如 第十一章、第3节、一、二、十二、01、（一））
RE_BARE_CHAPTER_HEADING = re.compile(
    r"^(?:"
    r"第\s*[一二三四五六七八九十百千万零\d]+\s*[章回节卷部篇集]"
    r"|Chapter\s+\d+"
    r"|[一二三四五六七八九十百零]{1,4}"
    r"|\d{1,3}"
    r"|[（(]\s*[一二三四五六七八九十百零\d]{1,4}\s*[）)]"
    r")\s*$",
    re.I,
)

# 整本 TXT 首部元数据/目录行特征（用于段级首部剥离）
RE_FRONT_META_LINE = re.compile(
    r"(?:^(?:目录|CONTENTS|版权信息|版权声明|版权申明|推荐序|作者自序|自序|序言|序|引子|楔子|前言|译者序|致谢|年谱|出场人物表|献给.{0,16})$"
    r"|^(?:作\s*者|出\s*版\s*人|责任编辑|文字编辑|营销编辑|策划编辑|监\s*制|整体监制|封面设计|版式设计|校\s*对|出\s*版\s*社|发\s*行|印\s*刷|定\s*价|ISBN|书\s*名|译\s*者)[：:\s])",
    re.I,
)

# TXT/MD 章节切分标题
RE_CHAPTER_SPLIT = re.compile(
    r"^(?:"
    r"第[一二三四五六七八九十百千万零\d]+[章回节卷部篇集].{0,32}"
    r"|Chapter\s+\d+.{0,32}"
    r"|(?:导读|译者序|前言|后记|年谱|附录|参考文献|译注|版权信息|作者简介|出版说明|版权页|内容简介|编者按|代序|总序|再版序|新版序|致谢|目录)(?:[\s·—\-：:].{0,16})?"
    r")$",
    re.I,
)

# 残留尾注
RE_FOOTNOTE = re.compile(
    r"(?:\[\s*(?:注\s*)?\d{1,3}\s*\]|〔\s*(?:注\s*)?\d{1,3}\s*〕|【\s*注\s*\d{1,3}\s*】"
    r"|[①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳㉑㉒㉓㉔㉕㉖㉗㉘㉙㉚])"
)

# 电子书广告 / 水印 / 网站推广行
RE_AD_LINE = re.compile(
    r"(?:https?://|www\.[a-z0-9\-]+\.[a-z]{2,}|[a-z0-9\-]+\.(?:com|cn|net|org|cc|info|me|vip|xyz)\b"
    r"|TXT下载|电子书下载|更多精彩小说|更多免费电子书|精校版全本|本书由.{0,20}整理"
    r"|下载尽在|访问.{0,12}网|请关注微信公众号|微信公众号|扫描二维码|扫码关注"
    r"|Z-?Library|calibre|Kindle电子书|请支持正版|版权所有.*侵权必究"
    r"|ISBN[\s：:]*[\d\-Xx]{8,}|图书在版编目|在版编目（?CIP）?|印刷厂|发行部|定价[：:\s]*\d+(?:\.\d+)?元"
    r"|制作[:：].{0,20}(?:电子书|epub|mobi)|校对[:：].{0,20}(?:精校|整理)"
    r"|奇书网|笔趣阁|知轩藏书|无忧书城|久久小说|爱下电子书|80电子书|书朋网|好多书|好书友|下书网|txt小说网"
    r"|本书首发|求收藏|求推荐票|求月票|打赏|加QQ群|QQ群[：:\s]*\d{5,})",
    re.I,
)

# 纯页码 / 分隔符行
RE_PAGE_NUM = re.compile(
    r"^(?:[-—=_*·•~～\s]{3,}|第\s*\d{1,5}\s*页|\[\s*\d{1,5}\s*\]|\(\s*\d{1,5}\s*\)|\d{1,5}\s*/\s*\d{1,5}|\d{1,4})$"
)

# 中文引号区间
RE_CN_QUOTED = re.compile(r"“[^”\n]{1,600}”")
RE_MULTI_DASH = re.compile(r"(?:--+|—{3,}|――+)")
RE_ASCII_QUOTE_PAIR = re.compile(r'"([^"\n]{1,400})"')
RE_MULTI_BLANK = re.compile(r"\n{3,}")

# 均衡配比默认配置（120分标准：单风味严格 <=20%，<150万王牌作家仅在 train 集内 1.8x~2.5x 温和上采样）
DEFAULT_BALANCE_CONFIG = {
    "max_author_chars": 6_500_000,      # 单个大户作家封顶 650 万汉字
    "max_genre_ratio": 0.20,            # 单一主风味严格封顶 20%
    "upsample_authors": {
        "博尔赫斯": 2.5,
        "芥川龙之介": 2.5,
        "鲁迅": 2.3,
        "卡夫卡": 2.2,
        "吴承恩": 2.2,
        "菲利普迪克": 2.2,
        "马尔克斯": 2.2,
        "曹雪芹": 2.0,
        "大仲马": 2.0,
        "海明威": 2.0,
        "施耐庵": 2.0,
        "斯蒂芬金": 2.0,
        "阿瑟克拉克": 1.9,
        "柯南道尔": 1.8,
        "洛夫克拉夫特": 1.8,
        "托尔金": 1.8,
        "莎士比亚": 1.8,
    },
}


def decode_bytes(data: bytes) -> Tuple[str, str]:
    for enc in ("utf-8-sig", "utf-8", "gb18030", "big5", "utf-16"):
        try:
            return data.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace"), "utf-8-replace"


def extract_epub_chapters(path: Path) -> List[Tuple[str, str]]:
    """按 XHTML 文件提取 EPUB 章节列表：(chapter_name, text)"""
    chapters: List[Tuple[str, str]] = []
    try:
        with zipfile.ZipFile(path, "r") as zf:
            names = [
                n for n in zf.namelist()
                if n.lower().endswith((".xhtml", ".html", ".htm", ".xml"))
                and not any(
                    skip in n.lower()
                    for skip in ("toc.", "nav.", "content.opf", "container.xml", "meta-inf/", "ncx", "cover.")
                )
            ]
            names.sort()
            for name in names:
                try:
                    raw = zf.read(name)
                except Exception:
                    continue
                txt, _ = decode_bytes(raw)
                txt = RE_SCRIPT_STYLE.sub("\n", txt)
                txt = RE_BLOCK_TAG.sub("\n", txt)
                txt = RE_TAG.sub("", txt)
                txt = html.unescape(txt)
                txt = txt.replace("\r\n", "\n").replace("\r", "\n")
                txt = "\n".join(line.strip() for line in txt.split("\n"))
                txt = RE_MULTI_BLANK.sub("\n\n", txt).strip()
                if txt:
                    chapters.append((Path(name).name, txt))
    except Exception:
        return []
    return chapters


def split_txt_chapters(text: str, filename: str) -> List[Tuple[str, str]]:
    """按章节标题切分 TXT/MD 为 (title, body) 列表"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    chapters: List[Tuple[str, str]] = []
    cur_title = filename
    cur_lines: List[str] = []

    for line in lines:
        s = line.strip()
        if s and len(s) <= 40 and RE_CHAPTER_SPLIT.match(s):
            if cur_lines:
                body = "\n".join(cur_lines).strip()
                if body:
                    chapters.append((cur_title, body))
            cur_title = s
            cur_lines = [s]
        else:
            cur_lines.append(line)

    if cur_lines:
        body = "\n".join(cur_lines).strip()
        if body:
            chapters.append((cur_title, body))
    return chapters


def detect_non_body_reason(title: str, text: str) -> Optional[str]:
    """检测章节/XHTML 是否为非正文辅文卷，返回命中关键词"""
    # 安全护栏：超过 18,000 字符的整书/合集切片绝不能因首部出现“前言/年谱/目录”而被整本误杀
    if len(text) > 18_000:
        return None
    candidates = [title.strip()]
    for line in text.split("\n")[:4]:
        s = line.strip()
        if s and len(s) <= 28:
            candidates.append(s)
    for c in candidates:
        m = RE_NON_BODY_HEADING.match(c)
        if m:
            return m.group("kw")
    # 兜底：极短章节且前 3 行出现版权/出版关键词
    head = "\n".join(text.split("\n")[:8])
    if len(RE_HAN.findall(text)) < 800 and re.search(r"(?:图书在版编目|ISBN[\s：:]*\d|版权所有|出版发行)", head, re.I):
        return "版权信息"
    return None


def normalize_text(text: str) -> Tuple[str, int, int, int]:
    """
    清理正文并返回: (cleaned_text, footnotes_removed, ad_lines_removed, trad_chars_converted)
    """
    lines = text.split("\n")
    kept_lines: List[str] = []
    ad_removed = 0
    fn_removed = 0

    for line in lines:
        s = line.strip()
        if not s:
            if kept_lines and kept_lines[-1] != "":
                kept_lines.append("")
            continue
        if RE_PAGE_NUM.match(s):
            ad_removed += 1
            continue
        if len(s) <= 120 and RE_AD_LINE.search(s):
            ad_removed += 1
            continue
        # 过滤单行孤立人物生平译注
        if len(s) <= 240 and RE_BIO_FOOTNOTE.match(s):
            ad_removed += 1
            continue
        if RE_GARBLED.search(s):
            s = RE_GARBLED.sub("", s)
        # 清理残留反斜杠与古籍段首数字粘连（如 106桓玄）
        if "\\" in s:
            s = s.replace("\\", "")
        new_s = RE_LEADING_NUM_GLUE.sub("", s)
        # 清理残留尾注
        new_s, n_fn = RE_FOOTNOTE.subn("", new_s)
        fn_removed += n_fn
        # 规范化中文引号（仅对包裹中文或长句的成对 ASCII 双引号做替换）
        new_s = RE_ASCII_QUOTE_PAIR.sub(
            lambda m: f"“{m.group(1)}”" if RE_HAN.search(m.group(1)) else m.group(0),
            new_s,
        )
        # 弯引号统一与破折号统一
        new_s = new_s.replace("「", "“").replace("」", "”").replace("『", "‘").replace("』", "’")
        new_s = RE_MULTI_DASH.sub("——", new_s)
        # 压缩行内多余空格
        new_s = re.sub(r"[ \t\u3000]{2,}", " ", new_s).strip()
        if new_s:
            kept_lines.append(new_s)

    cleaned = "\n".join(kept_lines).strip()
    cleaned = RE_MULTI_BLANK.sub("\n\n", cleaned)

    # t2s 简体化检查
    trad_converted = 0
    if _OPENCC_CHAR_TRANS is not None:
        converted = cleaned
        if _OPENCC_PHRASE_RE is not None:
            converted = _OPENCC_PHRASE_RE.sub(lambda m: _OPENCC_PHRASE_MAP[m.group(0)], converted)
        converted = converted.translate(_OPENCC_CHAR_TRANS)
        # 还原“乾”在专名/易经词中的正确字形（避免 TSCharacters 首选“干”误伤）
        if "干隆" in converted or "干坤" in converted or "干卦" in converted or "干清" in converted:
            converted = (
                converted.replace("干隆", "乾隆")
                .replace("干坤", "乾坤")
                .replace("干卦", "乾卦")
                .replace("干清", "乾清")
            )
        if converted != cleaned:
            trad_converted = sum(1 for a, b in zip(cleaned, converted) if a != b) + abs(len(cleaned) - len(converted))
            cleaned = converted
    elif _OPENCC_T2S is not None:
        converted = _OPENCC_T2S.convert(cleaned)
        if converted != cleaned:
            trad_converted = sum(1 for a, b in zip(cleaned, converted) if a != b)
            cleaned = converted
    else:
        hits = len(_RE_TRAD_HIT.findall(cleaned))
        if hits > 0:
            cleaned = cleaned.translate(_TRAD_TRANS)
            trad_converted = hits

    return cleaned, fn_removed, ad_removed, trad_converted


# ---- 纯 Python MinHash + LSH 近似去重 ----

class MinHashDeduplicator:
    """基于 5-gram 汉字 shingle 的确定性 MinHash + LSH 去重器（零外部依赖）"""
    NUM_PERM = 64
    NUM_BANDS = 16
    ROWS_PER_BAND = 4  # 16 * 4 = 64
    PRIME = (1 << 61) - 1

    def __init__(self, jaccard_threshold: float = 0.80, seed: int = 2026):
        self.threshold = jaccard_threshold
        rng = random.Random(seed)
        self._a = [rng.randint(1, self.PRIME - 1) for _ in range(self.NUM_PERM)]
        self._b = [rng.randint(0, self.PRIME - 1) for _ in range(self.NUM_PERM)]
        self.exact_seen: Dict[str, str] = {}
        self.buckets: List[Dict[Tuple[int, ...], List[int]]] = [defaultdict(list) for _ in range(self.NUM_BANDS)]
        self.sigs: List[List[int]] = []
        self.labels: List[str] = []

    @staticmethod
    def _han_only(text: str) -> str:
        return "".join(RE_HAN.findall(text))

    @staticmethod
    def _shingle_hashes(han_text: str, k: int = 5, max_shingles: int = 400) -> set[int]:
        n = len(han_text)
        if n < k:
            return {hashlib.blake2b(han_text.encode("utf-8"), digest_size=8).digest()[0]} if han_text else set()
        step = max(1, (n - k) // max_shingles)
        out: set[int] = set()
        for i in range(0, n - k + 1, step):
            sh = han_text[i:i + k]
            h = int.from_bytes(hashlib.blake2b(sh.encode("utf-8"), digest_size=8).digest(), "little")
            out.add(h)
        return out

    def _signature(self, shingles: set[int]) -> List[int]:
        p = self.PRIME
        sig = [p] * self.NUM_PERM
        if not shingles:
            return sig
        for h in shingles:
            h_mod = h % p
            for i in range(self.NUM_PERM):
                v = (self._a[i] * h_mod + self._b[i]) % p
                if v < sig[i]:
                    sig[i] = v
        return sig

    def check_and_add(self, doc_id: str, text: str) -> Optional[Tuple[str, str, float]]:
        """
        返回 None 表示保留（非重复）；
        返回 (reason, matched_doc_id, score) 表示拦截为重复。
        """
        han = self._han_only(text)
        if len(han) < 120:
            return None

        # 1) 精确哈希
        sha = hashlib.sha1(han.encode("utf-8")).hexdigest()
        if sha in self.exact_seen:
            return ("exact_hash", self.exact_seen[sha], 1.0)
        self.exact_seen[sha] = doc_id

        # 2) MinHash LSH 近似去重
        shingles = self._shingle_hashes(han)
        sig = self._signature(shingles)

        candidates: set[int] = set()
        band_keys: List[Tuple[int, ...]] = []
        r = self.ROWS_PER_BAND
        for b in range(self.NUM_BANDS):
            key = tuple(sig[b * r:(b + 1) * r])
            band_keys.append(key)
            for idx in self.buckets[b].get(key, ()):
                candidates.add(idx)

        best_idx = -1
        best_sim = 0.0
        for idx in candidates:
            other = self.sigs[idx]
            matches = sum(1 for x, y in zip(sig, other) if x == y)
            sim = matches / self.NUM_PERM
            if sim > best_sim:
                best_sim = sim
                best_idx = idx

        if best_idx >= 0 and best_sim >= self.threshold:
            return ("minhash_lsh", self.labels[best_idx], round(best_sim, 3))

        cur_idx = len(self.sigs)
        self.sigs.append(sig)
        self.labels.append(doc_id)
        for b, key in enumerate(band_keys):
            self.buckets[b][key].append(cur_idx)
        return None


def clean_genre_tag(genre_dir_name: str) -> str:
    """01_武侠江湖 -> 武侠江湖"""
    return re.sub(r"^\d+_", "", genre_dir_name).strip()


def clean_author_tag(author_dir_name: str) -> str:
    """_群星 -> 群星"""
    return "群星" if author_dir_name == "_群星" else author_dir_name.strip()


def classify_micro_tag(text: str) -> Tuple[str, float]:
    """按中文引号（“...”）字符占比打微标签"""
    total = len(re.sub(r"\s+", "", text)) or 1
    quoted_chars = sum(len(m.group(0)) for m in RE_CN_QUOTED.finditer(text))
    ratio = quoted_chars / total
    if ratio > 0.40:
        return "对白", ratio
    elif ratio < 0.10:
        return "描写", ratio
    else:
        return "叙事", ratio


def chunk_paragraphs(text: str, min_chars: int = 600, max_chars: int = 1200) -> List[str]:
    """按自然段落切分为约 600~1,200 字的完整叙事块"""
    paras = [p.strip() for p in text.split("\n") if p.strip()]
    chunks: List[str] = []
    buf: List[str] = []
    buf_len = 0

    for p in paras:
        plen = len(p)
        # 若单段超长，按句号/问号/叹号切开
        if plen > max_chars:
            if buf:
                chunks.append("\n".join(buf))
                buf, buf_len = [], 0
            sents = re.split(r"(?<=[。！？!?…”])", p)
            sub = ""
            for sent in sents:
                if not sent:
                    continue
                if len(sub) + len(sent) > max_chars and len(sub) >= min_chars:
                    chunks.append(sub.strip())
                    sub = sent
                else:
                    sub += sent
            if sub.strip():
                if len(sub) >= 200:
                    chunks.append(sub.strip())
                else:
                    buf = [sub.strip()]
                    buf_len = len(sub.strip())
            continue

        if buf_len + plen > max_chars and buf_len >= min_chars:
            chunks.append("\n".join(buf))
            buf = [p]
            buf_len = plen
        else:
            buf.append(p)
            buf_len += plen

    if buf:
        tail = "\n".join(buf)
        if chunks and len(tail) < 280 and len(chunks[-1]) + len(tail) <= max_chars + 250:
            chunks[-1] = chunks[-1] + "\n" + tail
        elif len(tail) >= 150:
            chunks.append(tail)

    # 剥离每个切片首行孤立的纯章节标题行（如 第十一章、第3节）
    stripped_chunks: List[str] = []
    for ck in chunks:
        clines = ck.split("\n")
        while clines and RE_BARE_CHAPTER_HEADING.match(clines[0].strip()):
            clines.pop(0)
        rebuilt = "\n".join(clines).strip()
        if rebuilt:
            stripped_chunks.append(rebuilt)
    return stripped_chunks


@dataclass
class ChunkRecord:
    genre: str
    author: str
    micro_tag: str
    quote_ratio: float
    source: str
    chapter_id: str
    han_count: int
    text: str

    @property
    def tagged_text(self) -> str:
        return f"<|{self.genre}|><|{self.author}|><|{self.micro_tag}|>{self.text}"


def strip_leading_non_body_lines(text: str, max_scan_chars: int = 2400) -> Tuple[str, int]:
    """对整本 TXT 首部做段级非正文剥离（仅删头部目录/版权/编辑栏/孤立序号，遇到真正长正文句立刻停止）"""
    if len(text) <= 18_000:
        return text, 0
    lines = text.split("\n")
    # 快速判断是否包含头部非正文关键词
    head_non_empty = [l.strip() for l in lines[:6] if l.strip()]
    if not any(len(l) <= 28 and (RE_NON_BODY_HEADING.match(l) or RE_FRONT_META_LINE.search(l)) for l in head_non_empty[:4]):
        return text, 0
    cut = 0
    scanned = 0
    for i, raw in enumerate(lines):
        s = raw.strip()
        scanned += len(raw) + 1
        if scanned > max_scan_chars:
            break
        if not s:
            cut = i + 1
            continue
        if RE_FRONT_META_LINE.search(s) or RE_BARE_CHAPTER_HEADING.match(s) or (len(s) <= 28 and RE_NON_BODY_HEADING.match(s)):
            cut = i + 1
            continue
        # 典型目录条目（短行且无句末标点）
        if len(s) <= 32 and not re.search(r"[。！？!?]", s):
            cut = i + 1
            continue
        # 一旦遇到真正包含句末标点的正文长句，立即停止剥离
        if len(s) >= 36 and re.search(r"[。！？!?]", s):
            break
        cut = i + 1
    if cut > 0:
        return "\n".join(lines[cut:]).lstrip(), cut
    return text, 0


def apply_balancing(
    records: List[ChunkRecord],
    balance_cfg: dict,
    seed: int = 2026,
) -> Tuple[List[ChunkRecord], List[dict]]:
    """可配置均衡配比：大户作家/大类温和封顶 + 小体量名家温和上采样"""
    rng = random.Random(seed)
    max_author = int(balance_cfg.get("max_author_chars", 8_000_000))
    upsample_map: Dict[str, float] = balance_cfg.get("upsample_authors", {})
    max_genre_ratio = float(balance_cfg.get("max_genre_ratio", 0.22))

    by_author: Dict[Tuple[str, str], List[ChunkRecord]] = defaultdict(list)
    for r in records:
        by_author[(r.genre, r.author)].append(r)

    balanced: List[ChunkRecord] = []
    log: List[dict] = []

    for (genre, author), recs in sorted(by_author.items()):
        orig_chars = sum(r.han_count for r in recs)
        cur = list(recs)
        action = "keep"

        # 温和封顶
        if max_author > 0 and orig_chars > max_author:
            rng.shuffle(cur)
            kept: List[ChunkRecord] = []
            acc = 0
            for r in cur:
                if acc + r.han_count <= max_author:
                    kept.append(r)
                    acc += r.han_count
                if acc >= max_author:
                    break
            cur = kept
            action = f"cap->{max_author // 10_000}万"
        # 温和上采样
        elif author in upsample_map and upsample_map[author] > 1.0:
            factor = float(upsample_map[author])
            whole = int(factor)
            frac = factor - whole
            extra_n = int(round(len(cur) * frac))
            expanded = cur * whole
            if extra_n > 0:
                expanded.extend(rng.sample(cur, min(extra_n, len(cur))))
            cur = expanded
            action = f"upsample×{factor:.1f}"

        new_chars = sum(r.han_count for r in cur)
        log.append({
            "genre": genre,
            "author": author,
            "orig_chars": orig_chars,
            "new_chars": new_chars,
            "orig_chunks": len(recs),
            "new_chunks": len(cur),
            "action": action,
        })
        balanced.extend(cur)

    # 检查大类占比温和封顶（仅当总盘子够大时生效）
    total_chars = sum(r.han_count for r in balanced)
    if total_chars > 0 and 0 < max_genre_ratio < 1.0:
        cap_genre_chars = int(total_chars * max_genre_ratio)
        by_genre: Dict[str, List[ChunkRecord]] = defaultdict(list)
        for r in balanced:
            by_genre[r.genre].append(r)
        final: List[ChunkRecord] = []
        for g, grecs in sorted(by_genre.items()):
            gchars = sum(r.han_count for r in grecs)
            if gchars > cap_genre_chars:
                rng.shuffle(grecs)
                kept: List[ChunkRecord] = []
                acc = 0
                for r in grecs:
                    if acc + r.han_count <= cap_genre_chars:
                        kept.append(r)
                        acc += r.han_count
                    if acc >= cap_genre_chars:
                        break
                final.extend(kept)
            else:
                final.extend(grecs)
        balanced = final

    return balanced, log


def run_pipeline(args: argparse.Namespace) -> None:
    t0 = time.time()
    raw_dir: Path = args.raw
    mode = "full" if args.full else "dry-run"
    rng = random.Random(args.seed)

    if not raw_dir.exists():
        print(f"[ERROR] raw 目录不存在: {raw_dir}", file=sys.stderr)
        sys.exit(1)

    deduper = MinHashDeduplicator(jaccard_threshold=args.jaccard, seed=args.seed)
    skipped_sections = Counter()
    skipped_examples: List[Tuple[str, str, str]] = []
    dedup_logs: List[dict] = []
    total_fn_removed = 0
    total_ad_removed = 0
    total_trad_converted = 0
    total_files = 0
    total_chapters_kept = 0
    total_chapters_skipped = 0
    total_chapters_deduped = 0

    genre_chunk_counts = Counter()
    genre_han_counts = Counter()
    author_han_counts = Counter()
    author_chunk_counts = Counter()
    micro_counts = Counter()
    micro_han = Counter()
    all_records: List[ChunkRecord] = []

    genres = sorted([d for d in raw_dir.iterdir() if d.is_dir()], key=lambda x: x.name)
    for gdir in genres:
        genre_tag = clean_genre_tag(gdir.name)
        authors = sorted([d for d in gdir.iterdir() if d.is_dir()], key=lambda x: (x.name == "_群星", x.name))
        for adir in authors:
            author_tag = clean_author_tag(adir.name)
            files = sorted([f for f in adir.rglob("*") if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS])
            for f in files:
                total_files += 1
                ext = f.suffix.lower()
                rel = f"{gdir.name}/{adir.name}/{f.name}"

                if ext == ".epub":
                    chapters = extract_epub_chapters(f)
                else:
                    try:
                        text, _ = decode_bytes(f.read_bytes())
                    except Exception:
                        continue
                    chapters = split_txt_chapters(text, f.name)

                for ch_title, ch_text in chapters:
                    # 非正文卷拦截
                    skip_kw = detect_non_body_reason(ch_title, ch_text)
                    if skip_kw is not None:
                        skipped_sections[skip_kw] += 1
                        total_chapters_skipped += 1
                        if len(skipped_examples) < 30:
                            skipped_examples.append((skip_kw, rel, ch_title[:40]))
                        continue

                    cleaned, n_fn, n_ad, n_trad = normalize_text(ch_text)
                    cleaned, n_hdr_stripped = strip_leading_non_body_lines(cleaned)
                    total_fn_removed += n_fn
                    total_ad_removed += n_ad + n_hdr_stripped
                    total_trad_converted += n_trad

                    if len(RE_HAN.findall(cleaned)) < 120:
                        continue

                    # 精确哈希 + MinHash 近似去重
                    doc_id = f"{rel}::{ch_title[:36]}"
                    dup = deduper.check_and_add(doc_id, cleaned)
                    if dup is not None:
                        reason, matched_id, score = dup
                        total_chapters_deduped += 1
                        dedup_logs.append({
                            "reason": reason,
                            "score": score,
                            "dropped": doc_id,
                            "kept": matched_id,
                        })
                        continue

                    total_chapters_kept += 1
                    chunks = chunk_paragraphs(cleaned, min_chars=args.min_chars, max_chars=args.max_chars)
                    for ck in chunks:
                        han_n = len(RE_HAN.findall(ck))
                        if han_n < 100:
                            continue
                        mtag, qratio = classify_micro_tag(ck)
                        rec = ChunkRecord(
                            genre=genre_tag,
                            author=author_tag,
                            micro_tag=mtag,
                            quote_ratio=qratio,
                            source=rel,
                            chapter_id=doc_id,
                            han_count=han_n,
                            text=ck,
                        )
                        all_records.append(rec)
                        genre_chunk_counts[genre_tag] += 1
                        genre_han_counts[genre_tag] += han_n
                        author_han_counts[(genre_tag, author_tag)] += han_n
                        author_chunk_counts[(genre_tag, author_tag)] += 1
                        micro_counts[mtag] += 1
                        micro_han[mtag] += han_n

    elapsed = time.time() - t0
    total_chunks = len(all_records)
    total_han = sum(genre_han_counts.values())

    # 写出拦截明细日志
    dedup_log_path = WORK_DIR / "clean_dedup_log.jsonl"
    with dedup_log_path.open("w", encoding="utf-8") as fout:
        for item in dedup_logs:
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")

    # 读取配比配置
    balance_cfg = DEFAULT_BALANCE_CONFIG
    if args.balance_config and args.balance_config.exists():
        balance_cfg = json.loads(args.balance_config.read_text(encoding="utf-8"))

    # 120分标准：先按书/章节边界严格切分 98% train / 2% val，再只对 train 执行均衡与温和上采样，彻底根除泄漏！
    split_rng = random.Random(args.seed + 7)
    by_author_ch: Dict[Tuple[str, str], Dict[str, List[ChunkRecord]]] = defaultdict(lambda: defaultdict(list))
    for r in all_records:
        by_author_ch[(r.genre, r.author)][r.chapter_id].append(r)

    raw_train_records: List[ChunkRecord] = []
    val_records: List[ChunkRecord] = []
    for (g, a), ch_map in sorted(by_author_ch.items()):
        ch_ids = sorted(ch_map.keys())
        if len(ch_ids) >= 20:
            split_rng.shuffle(ch_ids)
            n_val_ch = max(1, int(round(len(ch_ids) * 0.02)))
            val_ch_set = set(ch_ids[:n_val_ch])
            for cid in ch_ids:
                if cid in val_ch_set:
                    val_records.extend(ch_map[cid])
                else:
                    raw_train_records.extend(ch_map[cid])
        else:
            # 单本/少章大文件：按连续块边界切出尾部 2% 作为验证集，避免与训练集交错
            for cid in ch_ids:
                recs = ch_map[cid]
                if len(recs) >= 30:
                    cut = max(1, int(round(len(recs) * 0.98)))
                    raw_train_records.extend(recs[:cut])
                    val_records.extend(recs[cut:])
                else:
                    raw_train_records.extend(recs)

    # 仅对 train 执行封顶与小体量名家 1.8x~2.5x 温和上采样！
    train_balanced, balance_log = apply_balancing(raw_train_records, balance_cfg, seed=args.seed)

    # 强制 SHA-256 零泄漏断言（去重正文级：train ∩ val == 0）
    val_hashes = {hashlib.sha256(r.text.encode("utf-8")).hexdigest() for r in val_records}
    train_balanced = [r for r in train_balanced if hashlib.sha256(r.text.encode("utf-8")).hexdigest() not in val_hashes]
    train_hashes = {hashlib.sha256(r.text.encode("utf-8")).hexdigest() for r in train_balanced}
    overlap_cnt = len(train_hashes & val_hashes)
    assert overlap_cnt == 0, f"[FATAL] Train/Val 存在 {overlap_cnt} 条正文泄漏！"

    # 全局随机打乱 train（固定种子），避免连续百步只喂同一本书
    shuffle_rng = random.Random(args.seed + 99)
    shuffle_rng.shuffle(train_balanced)
    balanced_records = train_balanced

    if args.full:
        out_path = WORK_DIR / "cleaned_balanced.jsonl"
        with out_path.open("w", encoding="utf-8") as fout:
            for r in train_balanced:
                fout.write(json.dumps({
                    "genre": r.genre,
                    "author": r.author,
                    "micro_tag": r.micro_tag,
                    "quote_ratio": round(r.quote_ratio, 4),
                    "han_count": r.han_count,
                    "source": r.source,
                    "text": r.tagged_text,
                }, ensure_ascii=False) + "\n")
        train_path = WORK_DIR / "train.jsonl"
        val_path = WORK_DIR / "val.jsonl"
        for p, subset in ((train_path, train_balanced), (val_path, val_records)):
            with p.open("w", encoding="utf-8") as fout:
                for r in subset:
                    fout.write(json.dumps({
                        "genre": r.genre,
                        "author": r.author,
                        "micro_tag": r.micro_tag,
                        "quote_ratio": round(r.quote_ratio, 4),
                        "han_count": r.han_count,
                        "source": r.source,
                        "text": r.tagged_text,
                    }, ensure_ascii=False) + "\n")
        # 统计均衡后 train 的分布
        tr_genre_han = Counter()
        tr_genre_chk = Counter()
        tr_author_han = Counter()
        tr_author_chk = Counter()
        for r in train_balanced:
            tr_genre_han[r.genre] += r.han_count
            tr_genre_chk[r.genre] += 1
            tr_author_han[f"{r.genre}/{r.author}"] += r.han_count
            tr_author_chk[f"{r.genre}/{r.author}"] += 1
        # 保存结构化统计 JSON 供后续汇总与分词器使用
        stats_path = WORK_DIR / "clean_full_stats.json"
        stats_payload = {
            "t2s_engine": T2S_ENGINE,
            "files": total_files,
            "kept_chapters": total_chapters_kept,
            "skipped_chapters": total_chapters_skipped,
            "deduped_chapters": total_chapters_deduped,
            "footnotes_removed": total_fn_removed,
            "ad_lines_removed": total_ad_removed,
            "trad_chars_converted": total_trad_converted,
            "raw_cleaned_chunks": total_chunks,
            "raw_cleaned_han": total_han,
            "balanced_chunks": len(train_balanced),
            "balanced_han": sum(r.han_count for r in train_balanced),
            "train_chunks": len(train_balanced),
            "val_chunks": len(val_records),
            "train_val_sha256_overlap": overlap_cnt,
            "train_balanced_genre_han": dict(tr_genre_han),
            "train_balanced_genre_chunks": dict(tr_genre_chk),
            "train_balanced_author_han": dict(tr_author_han),
            "train_balanced_author_chunks": dict(tr_author_chk),
            "genre_han": dict(genre_han_counts),
            "genre_chunks": dict(genre_chunk_counts),
            "author_han": {f"{g}/{a}": n for (g, a), n in author_han_counts.items()},
            "author_chunks": {f"{g}/{a}": n for (g, a), n in author_chunk_counts.items()},
            "micro_counts": dict(micro_counts),
            "micro_han": dict(micro_han),
            "skipped_sections": dict(skipped_sections),
            "elapsed_sec": round(elapsed, 1),
        }
        stats_path.write_text(json.dumps(stats_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[FULL] 已写出 {len(train_balanced):,} 条全局打乱均衡训练切片 -> {out_path}")
        print(f"[FULL] train={len(train_balanced):,} | val={len(val_records):,} | SHA256 overlap={overlap_cnt}")

    # 随机盲抽 25 条（尽量覆盖不同主风味与三种微标签）
    sample_records: List[ChunkRecord] = []
    if all_records:
        buckets: Dict[Tuple[str, str], List[ChunkRecord]] = defaultdict(list)
        for r in all_records:
            buckets[(r.genre, r.micro_tag)].append(r)
        keys = list(buckets.keys())
        rng.shuffle(keys)
        # 先按 (genre, micro_tag) 轮询抽样确保多样性
        for k in keys:
            if len(sample_records) >= 25:
                break
            sample_records.append(rng.choice(buckets[k]))
        if len(sample_records) < 25:
            remaining = [r for r in all_records if r not in sample_records]
            rng.shuffle(remaining)
            sample_records.extend(remaining[: 25 - len(sample_records)])

    # 生成 Markdown 报告
    lines: List[str] = []
    lines.append(f"# `world-lit-nanochat` Phase 2 清洗与打标试跑验货报告（mode=`{mode}`）")
    lines.append("")
    lines.append("## 1. 总体处理概览")
    lines.append("")
    lines.append(f"- 运行模式：`{mode}`（耗时 `{elapsed:.1f}s`）")
    lines.append(f"- 繁简转换引擎：`{T2S_ENGINE}`")
    lines.append(f"- 扫描文件数：**{total_files}**")
    lines.append(f"- 保留正文章节：**{total_chapters_kept:,}** | 拦截非正文卷：**{total_chapters_skipped:,}** | 去重拦截章节：**{total_chapters_deduped:,}**")
    lines.append(f"- 清理残留尾注：**{total_fn_removed:,}** 处 | 清理广告/水印/页码行：**{total_ad_removed:,}** 行 | 繁体规范化字数：**{total_trad_converted:,}** 字")
    lines.append(f"- 切分产出叙事块：**{total_chunks:,}** 条 | 清洗后有效汉字：**{total_han / 10_000:,.1f} 万**")
    lines.append(f"- 去重明细日志：`.work/clean_dedup_log.jsonl`（共 `{len(dedup_logs)}` 条）")
    lines.append("")

    # 2. 非正文卷拦截统计
    lines.append("## 2. 被拦截的非正文卷统计")
    lines.append("")
    if skipped_sections:
        lines.append("| 命中关键词 | 拦截章节数 |")
        lines.append("| :--- | ---: |")
        for kw, cnt in skipped_sections.most_common():
            lines.append(f"| `{kw}` | {cnt:,} |")
    else:
        lines.append("- 未命中非正文卷。")
    lines.append("")
    if skipped_examples:
        lines.append("抽样拦截示例（最多 12 条）：")
        for kw, rel, title in skipped_examples[:12]:
            lines.append(f"- `[{kw}]` `{rel}` → `{title}`")
        lines.append("")

    # 3. 去重命中统计
    lines.append("## 3. 精确哈希 + MinHash 近似去重命中统计")
    lines.append("")
    dedup_by_reason = Counter(d["reason"] for d in dedup_logs)
    lines.append(f"- 精确哈希 (`exact_hash`)：**{dedup_by_reason['exact_hash']:,}** 章节")
    lines.append(f"- MinHash LSH (`minhash_lsh`, Jaccard≥{args.jaccard:.2f})：**{dedup_by_reason['minhash_lsh']:,}** 章节")
    if dedup_logs:
        lines.append("")
        lines.append("去重拦截示例（前 10 条）：")
        for item in dedup_logs[:10]:
            lines.append(
                f"- `[{item['reason']} sim={item['score']}]` 丢弃 `{item['dropped']}`（重复于 `{item['kept']}`）"
            )
    lines.append("")

    # 4. 三层标签分布
    lines.append("## 4. 三层控制标签分布")
    lines.append("")
    lines.append("### 4.1 微标签（第 3 层）分布")
    lines.append("")
    lines.append("| 微标签 | 判定规则（中文引号字符占比） | 切片数 | 占比 | 汉字数 |")
    lines.append("| :--- | :--- | ---: | ---: | ---: |")
    for tag, rule in [("对白", "> 40%"), ("叙事", "10% ~ 40%"), ("描写", "< 10%")]:
        cnt = micro_counts[tag]
        pct = cnt / total_chunks * 100.0 if total_chunks else 0.0
        han = micro_han[tag]
        lines.append(f"| `<|{tag}|>` | {rule} | {cnt:,} | {pct:.1f}% | {han / 10_000:,.1f} 万 |")
    lines.append("")

    lines.append("### 4.2 主风味（第 1 层）分布")
    lines.append("")
    lines.append("| 主风味标签 | 切片数 | 清洗后汉字 | 占比 |")
    lines.append("| :--- | ---: | ---: | ---: |")
    for g, cnt in genre_chunk_counts.most_common():
        han = genre_han_counts[g]
        pct = han / total_han * 100.0 if total_han else 0.0
        lines.append(f"| `<|{g}|>` | {cnt:,} | {han / 10_000:,.1f} 万 | {pct:.1f}% |")
    lines.append("")

    # 5. 配比模块预览
    lines.append("## 5. 均衡配比模块预览（留待 `--full` 调用）")
    lines.append("")
    lines.append(f"- 单作家封顶：`{balance_cfg.get('max_author_chars', 0) / 10_000:,.0f} 万` | 单风味上限占比：`{balance_cfg.get('max_genre_ratio', 0)*100:.0f}%`")
    lines.append(f"- 上采样名家：`{balance_cfg.get('upsample_authors', {})}`")
    changed = [b for b in balance_log if b["action"] != "keep"]
    if changed:
        lines.append("")
        lines.append("| 主风味 | 作家 | 原始汉字 | 调整后汉字 | 策略 |")
        lines.append("| :--- | :--- | ---: | ---: | :--- |")
        for b in changed:
            lines.append(
                f"| `{b['genre']}` | `{b['author']}` | {b['orig_chars']/10_000:,.1f} 万 | {b['new_chars']/10_000:,.1f} 万 | `{b['action']}` |"
            )
    lines.append("")

    # 6. 随机盲抽 25 条真实切片样例
    lines.append("## 6. 随机盲抽 25 条清洗后真实切片样例")
    lines.append("")
    for idx, r in enumerate(sample_records, 1):
        preview = r.text.replace("\n", " / ")
        if len(preview) > 220:
            preview = preview[:220] + "……"
        lines.append(
            f"### 样例 {idx:02d} · `<|{r.genre}|><|{r.author}|><|{r.micro_tag}|>`（引号占比 {r.quote_ratio*100:.1f}% · {r.han_count} 字）"
        )
        lines.append(f"- 来源：`{r.source}`")
        lines.append(f"> {preview}")
        lines.append("")

    report_path = WORK_DIR / "clean_dryrun_report.md" if not args.full else WORK_DIR / "clean_full_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] 报告已写入: {report_path}")
    print(
        f"[STATS] files={total_files} kept_ch={total_chapters_kept} skipped_ch={total_chapters_skipped} "
        f"dedup_ch={total_chapters_deduped} chunks={total_chunks} han={total_han/10_000:.1f}万 elapsed={elapsed:.1f}s"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="world-lit-nanochat Phase 2 cleaning, dedup & 3-layer tagging pipeline")
    parser.add_argument("--raw", type=Path, default=RAW_DIR, help="raw directory path")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true", help="试跑验货模式（默认）")
    group.add_argument("--full", action="store_true", help="正式产出均衡 JSONL")
    parser.add_argument("--min-chars", type=int, default=600, help="叙事块最小长度")
    parser.add_argument("--max-chars", type=int, default=1200, help="叙事块最大长度")
    parser.add_argument("--jaccard", type=float, default=0.80, help="MinHash 近似去重 Jaccard 阈值")
    parser.add_argument("--balance-config", type=Path, default=None, help="可选均衡配比 JSON 配置")
    parser.add_argument("--seed", type=int, default=2026, help="随机种子")
    args = parser.parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
