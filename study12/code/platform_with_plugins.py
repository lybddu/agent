"""
整合 Gateway + Runtime + 插件系统 + 多通道

CLI 通道接收请求 → Gateway 路由 → Runtime 执行（带工具） → 返回结果 → Web 通道展示
"""

from dotenv import load_dotenv
from sympy import content, print_glsl

load_dotenv()

import os
import json
import re
from typing import Any

from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langchain_openai import ChatOpenAI

assert os.getenv("OPENAI_API_KEY"), "请先在项目根目录 .env 中配置 OPENAI_API_KEY"





