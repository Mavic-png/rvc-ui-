# RVC 1227 实时推理组件

来源为 [RVC-Project, 918fd76](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/tree/918fd76f949ee0f3449957f0f9f387dcb44b4590)。包含实时处理、推理、TorchGate、模型结构和 CPU 加速，见 LICENSE.txt。为与不同整合包共存，代码放入独立命名空间，复用 Studio 的 CUDA Graph 生命周期，补充了本地路径、索引和异常处理。上游音高、重采样、拼接和降噪逻辑保留。

[AstraF0 0.1.0](https://github.com/KdaiP/AstraF0/tree/f1b4d62dc9e71cae825133b83aad1dfa58d81478) 及其参数见 infer/astraf0/LICENSE.txt。原参数 SHA-256 为 439ea8a8d2b98ae8b58ac2ea72cbe0ece6b260b7a388293943bd68bd4edbf3c1。为离线升级，浮点张量无损转存为带显式形状和类型的 JSON 数据。加载不使用 pickle。Studio 和融合版仍由 Studio 的实时队列管理，融合版复用同一套音高模型。
