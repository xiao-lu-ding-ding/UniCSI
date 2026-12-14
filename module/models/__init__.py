"""
Model 模块

通过 init_register() 动态扫描并注册所有模块，不需要显式导入。
注册的模块：
- CsiModel: 统一模型包装器
- ChronosBase, encoder2, LayerNorm, MLP: 模型定义
- Chronos2MHA, Chronos2FeedForward, etc: 模型层
"""
