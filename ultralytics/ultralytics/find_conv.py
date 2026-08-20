# find_conv.py
import os
import inspect
# 直接从核心模块导入Conv类
from ultralytics.nn.modules.conv import Conv

# 获取Conv类的定义文件路径
conv_file_path = inspect.getfile(Conv)
# 转换为绝对路径（方便查看）
abs_path = os.path.abspath(conv_file_path)

# 输出核心信息
print("="*60)
print(f"Conv类的定义文件：{conv_file_path}")
print(f"Conv类的本地绝对路径：{abs_path}")
print("="*60)

# 验证：打印Conv类的初始化参数（确认是目标模块）
print("Conv类的__init__参数：")
print(inspect.signature(Conv.__init__))