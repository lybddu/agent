# 一、 流程设计：Problem framing → Plan → Search → Read → Synthesize → Critique


| 阶段                  | 含义          | 实现方式                     |
| ------------------- | ----------- | ------------------------ |
| **Problem framing** | 问题框架化，拆分子问题 | 任务分解模式（Week 10）          |
| **Plan**            | 制定研究计划      | LLM 生成计划（JSON）           |
| **Search**          | 多轮检索        | ToolPlugin（搜索工具）         |
| **Read**            | 阅读与分析       | LLM 摘要与提取                |
| **Synthesize**      | 整合成报告       | LLM 合成多来源信息              |
| **Critique**        | 自我审查        | LLM self-critique prompt |

# 二、 实战： 两个场景 Agent 

### 1. DeepResearch Agent 接入

- 注册 `"deep_research_agent"`；研究类问题（如“研究”“分析”“调查”）路由到该 Agent；DeepResearch Runtime 实现规划 → 检索 → 合成 → 引用。

### 2. ChatBI Agent 接入

- 注册 `"chatbi_agent"`；BI 类问题（如“查询”“数据”“报表”“指标”）路由到该 Agent；ChatBI Runtime 实现 SQL 生成 → review → 执行 → 解释（+ 可视化、多轮上下文）。

