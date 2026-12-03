# Protein Studio — Be UI 科研工作台

工作区共用 React 19 / TypeScript / Vite / Tailwind CSS 4 / Motion。静态构建与浏览器 API 网关由 `src.ui.workbench_server` 提供，不需要 Node 常驻服务。科研数据来自现有控制器的投影；示例数据仅出现在明确标注的内部组件页。

```sh
cd src/ui/studio
npm ci
npm run check
npm test
npm run build
```

在仓库目录运行：

```sh
.venv/bin/python -m src.ui.workbench_server --project "$PWD" --port 8766 serve
```

`http://127.0.0.1:8766/` 是正式入口，8765 为默认科研 API。`/legacy` 在生产模式跳回新工作台。前端进程不拥有科研队列、Pi 会话或 GPU 作业，单独重启它不会停止计算。仅监听本机；浏览器写入通过同源校验和短期前端令牌，由网关转交正确工作区的控制器令牌，不向页面暴露后者。

macOS 登录后常驻：运行 `.venv/bin/python -m src.ui.workbench_server --project "$PWD" install-service`，按输出的 `activate_argv` 执行 `launchctl bootstrap`。这是独立前端 LaunchAgent；不要为了更新页面重启科研控制器。已提交的 `dist/` 可直接运行；修改 React 源码后才需重新构建。

只读验收使用 `--read-only --port 18766 serve`。原型命令 `src.ui.preview_server` 默认只读，继续保留开发用途。浏览工作区不会启动科研控制器；离线工作区需显式点击“启动此工作区”。

## 组件来源与版本

使用 [Be UI](https://beui.dev/) 免费公开 registry，MIT 许可证保存在 `BEUI-LICENSE`。`BEUI-SOURCES.json` 记录 2026-11-12 获取的 29 个 registry 条目、文件、依赖与原始响应 SHA-256。上游未在 registry 响应提供统一发布号，使用这些内容哈希标识源码快照，不冒称某个发布版本。主题为官方 `https://beui.dev/theme.css`，保存在 `src/beui-theme.css`。

`tools/import-beui.py` 可重新获取指定条目；更新后需要查看差异并执行验收，不能无检查覆盖本地适配。唯一上游源码扩展是 Status Bar 的可选 `background`，用于在一个时段中按真实次数显示混合成功／失败／限流；重导入它时需要保留这项适配。

| 场景 | Be UI 来源 / 项目封装 |
|---|---|
| 侧栏、折叠、窄屏导航 | Animated Sidebar |
| 按钮、输入、图标提示 | Button / Input / Tooltip，集中封装在 `ui.tsx` |
| 搜索单选、角色与模型选择 | Combobox（显式传递可读 `textValue`） |
| 页签、展开行、provider | Tabs / Animated Collapsible |
| 卡片、状态、加载 | Card / Animated Badge / Loader |
| 列表与分页 | Table / Animated Pagination |
| 本地开关与优先级 | Switch / Sortable Stack（拖动及方向键） |
| 对象详情、确认与变更预览 | Drawer / Morphing Modal |
| 通知 | Animated Toast Stack / Alert |
| 目标草稿 | Message / Message Scroller / Prompt Input / Approval Card |
| 漏斗、时间线、调用观测 | Funnel Chart / Timeline / Status Bar |

Select、Multi Select、Popover、Sparkline 随所选 registry 保留供后续组合，本轮不强行创建没有业务数据的展示。`#view=components` 是维护用组件检视入口，涵盖正常、禁用、错误、空状态、加载、排序、分页、详情和观测。

专业视图例外：Mol* 蛋白 3D、canvas PAE、React/SVG 实时拓扑、GPU 矩阵和科研计数条。它们复用 Be UI 工具栏、选择器、卡片、通知和详情。Mol* 自带高级工具明确作为专业入口；没有用通用图表冒充结构或评价。通用图标为 Lucide，模型品牌标识复用项目本地 SVG，仅用于名称识别。

## 模块与状态边界

- `main.tsx`：导航、主题、快捷键、页面保留及全局详情入口。
- `data.tsx`：观测缓存、有限并行轻量 scope 读取、按身份隔离请求和 hash 路由。
- `domain.ts`：页面契约及复用的范围／协议／拓扑投影。科学分数缺失与真实零分区分。
- `Workbench.tsx` / `TopologyLinks.tsx`：当前任务、真实 agent / GPU 分配和四张等高卡片。没有关系记录就不画线。
- `Targets.tsx` / `Structure.tsx`：全靶点概览、同协议比较、一个 Mol* 实例、候选身份绑定和 PAE。
- `Operations.tsx`：Agent 与知识、节点/GPU。只读查询不追加记忆使用记录。
- `Models.tsx`：来源目录、角色档位、独立额度、真实观测；未编辑时更新配置，有草稿时保留本地编辑。
- `Details.tsx`：批次证据与简洁目标草稿。
- `ui.tsx` / `style.css`：通用控件封装、语义主题和密度。页面不各自实现另一套基础控件。

服务端观测、导航选择、未保存草稿分开管理。刷新只替换观测；整个网页重新加载会放弃临时草稿，主题和 provider 展开偏好保存在 localStorage。浏览器前进后退保留 hash 范围；跨靶点导航清理不适用协议和分支。

## 当前交付边界

生产模式已接通会话指挥、主脑引导、任务控制、工作区操作及模型配置草稿／应用／手动探测。模型探测不保存编辑；应用沿用控制器配置版本和回合边界生效机制。首页暂停／恢复／停止显示范围并要求确认；控制器能力不可用时保留明确提示。连接失败只报告结果未确认，不自动重发指令。

知识复核仍是本地影响预览。网关目录自动同步和新离线报告尚未接通；目录仅代表已登记模型。前端上线不代表这些功能已经完成，也不改变科学评价或后台调度语义。

发行提交包含 `dist/`，没有 Node 的机器也可运行 Python 工作台。旧生产面板不再作为入口；历史离线报告保留原样。具体接入证据见 `docs/02_system_design/workbench_production_2026-11-14.md`。
