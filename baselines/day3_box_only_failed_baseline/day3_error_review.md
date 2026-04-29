# \# Day3 果园域误差回顾

# 

# \## 基线模型

# \- model: D:\\orchard\_farmer\_group1\\runs\\orchard\_person\_v1\_e10\_640\\weights\\best.pt

# 

# \## 数据集

# \- val 路径: D:\\orchard\_farmer\_group1\\datasets\\orchard\_person\_v2\\images\\val

# \- 数据来源: Box Detector v2 转 person-only

# 

# \## 漏检

# \- 稍远距离的人经常读不到

# \- 多人同框时漏检明显

# \- 多人靠近或遮挡时框不稳

# 

# \## 误检

# \- 背景经常误读成人

# \- 多人场景下误读更明显

# \- 箱体附近相对还好，但整体背景误检仍然存在

# 

# \## 框不稳

# \- 多人时问题非常大

# \- 同框情况下框容易混乱

# 

# \## 结论

# \- 当前模型在果园域最差的 3 类场景：

# &#x20; 1. 多人同框

# &#x20; 2. 背景误检

# &#x20; 3. 远距离小人漏检

# \- 说明 Day2 通用 person baseline 与果园域存在明显域偏移

# \- 下一步继续按主线执行：先用 orchard\_person\_v2 做第一次微调，再看是否需要补 trunk\_v3 和自采远距/多人样本

