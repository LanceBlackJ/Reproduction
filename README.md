### 论文复现报告

#### 说明

本项目仅用于个人进行阅读论文和编写代码能力的训练，编写的代码会存在一定程度上的质量问题，同时受资源限制，本项目所用的模型及测试数据并不全面，且可能和原论文不一致，实验结果上有可能会与原论文的结果出现一定的出入，不代表原论文的结果有任何的问题。

#### Which Agent Causes Task Failures and When? On Automated Failure Attribution of LLM Multi-Agent Systems

2026年11月22日

本论文主要构建了一个用于做多智能体失败归因的数据集，并提出了三种方法让LLM进行失败原因归因验证，三种方法各有不同的适用场景，且整体的结果效果并不是特别的高。

#### Language Agent Tree Search Unifies Reasoning, Acting, and Planning in Language Models

2026年11月30日

本论文主要提出了一种结合蒙特卡洛树搜索增强LM的性能的办法。复现后，成功实现了相应的提升效果。

同时还在本实验上做了特定的结合记忆化搜索的改进。经过在Game of 24上增加相关记忆功能后，其结果加快了搜索效率，同时解决了token。

**ReAct: Synergizing Reasoning and Acting in Language Models**

12月11日

本论文主要通过让模型在生成的过程中增加环境的反馈信息，提高模型的决策准确度。

本论文的复现结果与原论文并不一致，ReAct的结果低于Act的结果，这可能与**Exploring the Necessity of Reasoning in LLM-based Agent Scenarios**文章中说的原因有关。

同时本实验的基础上我还增加了开启思考模式的实验，其结果在ReAct上有所提升，但在Act上有所下降。