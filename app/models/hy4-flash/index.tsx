import type { ModelDefinition } from "../registry";
import content from "./content.json";
import { FlashView } from "./view";
import "./layout.css";

export const hy4Flash: ModelDefinition={id:"hy4-flash",name:"HY4-Flash",resources:[
  {label:"CODE",description:`vLLM ${content.configSummary.sha.slice(0,8)}`,url:`https://github.com/vllm-project/vllm/tree/${content.configSummary.sha}/vllm/models/hy_v4_flash`},
  {label:"WEIGHTS",description:"Hy4-flash-FP8",url:`https://huggingface.co/tencent/Hy4-flash-FP8/tree/${content.configSummary.hf}`},
  {label:"CONFIG",description:"固定多模态配置",url:`https://huggingface.co/tencent/Hy4-flash-FP8/blob/${content.configSummary.hf}/config.json`},
  {label:"ASCEND",description:"950DT / 实验性",url:`https://github.com/vllm-project/vllm-ascend/blob/${content.configSummary.ascend}/docs/source/tutorials/models/HY4-Flash.md`},
],facts:[{value:"42",label:"语言主干层"},{value:"12 / 30",label:"DSA / SWA"},{value:"512 →16",label:"routed experts"},{value:"5",label:"DFly草稿层"}],View:FlashView};
