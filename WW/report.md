# 论文复现报告

论文题目：**Which Agent Causes Task Failures and When? On Automated Failure Attribution of LLM Multi-Agent Systems**，ICML 2025

## 论文贡献

论文主要构建了一个关于LLM多智能体系统失败归因的数据集Who&When，包含127个多智能体系统，184条失败案例。

论文同时设计并评估了三种不同的失败归因方法：

- All at once: 将完整的对话历史一次性提供给LLM，让LLM直接输出失败的智能体和时间
- Step by step: 逐步提供对话历史，让LLM根据当前得到的对话历史判断是否当前步失败
- Binary search: 二分搜索失败的时间，每次让LLM根据当前得到的对话历史判断失败的位置

经过评估，论文得到了如下的结论：

1. 完整的上下文更有利于识别失败Agent
2. 逐步提供上下文更有利于定位具体的错误位置
3. 不同的归因方法的优缺点在不同的LLM上基本保持一致
4. 随着上下文长度增加，失败归因的效果逐渐变差
5. 允许定位结果存在一定误差后，处理较长上下文的效果会提升
6. 三种方法在统计层面比实例层面归因效果更有效
7. 结合不同的归因方法，可以利用各自的优势提升性能

## 复现过程

受限于资源及时间限制，这里并未完全采用原文中使用的所有模型，而是在如下模型中进行了复现，且考虑到本网关对于上下文的限制，以及调用次数的限制，我们仅对三种归因方法及是否携带Ground truth的组合进行了测试。

- DeepSeek-V4-Flash-0731-W8A8
- GLM-4.6-W8A8
- Qwen3-8B
- Qwen3-32B

其中提示词与原文提供的提示词保持一致。

## 复现结果

由于部分样本的对话历史超过网关模型上下文的限制，Qwen3-8B和Qwen3-32B在部分测试中未能完全完成评估，二者在All at once和Binary search中各出现64条样本未完成测试，在下文报告结果的时候，将这些结果排除。

不同模型的结果如下：

| 模型 | 方法 | Agent Accuracy | Step Accuracy |
|---|---|---:|---:|
| DeepSeek-V4-Flash | All-at-Once | 57.44% | 14.58% |
| DeepSeek-V4-Flash | Step-by-Step | 32.74% | 16.96% |
| DeepSeek-V4-Flash | Binary Search | 29.76% | 6.55% |
| GLM-4.6 | All-at-Once | 59.82% | 16.37% |
| GLM-4.6 | Step-by-Step | 22.92% | 16.07% |
| GLM-4.6 | Binary Search | 31.55% | 8.93% |
| Qwen3-8B | All-at-Once | 58.63% | 10.12% |
| Qwen3-8B | Step-by-Step | 34.52% | 18.15% |
| Qwen3-8B | Binary Search | 33.33% | 14.88% |
| Qwen3-32B | All-at-Once | 60.12% | 11.61% |
| Qwen3-32B | Step-by-Step | 33.33% | 17.26% |
| Qwen3-32B | Binary Search | 40.18% | 20.83% |

不同方法的结果如下：

| 方法 | Agent Accuracy | Step Accuracy |
|---|---:|---:|
| All-at-Once | 59.00% | 13.17% |
| Step-by-Step | 30.88% | 17.11% |
| Binary Search | 33.71% | 12.80% |

和原论文相比，本次实验基本复现了All at once的方法更适合于智能体层面的归因，Step by step的方法更适合于步骤层面的归因。不过，Binary search在本次实验中的步骤归因表现略低于All at once，与原论文存在一定的差异，这可能是因为模型的不同以及上下文的限制。
