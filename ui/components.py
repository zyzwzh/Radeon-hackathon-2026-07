"""Gradio 组件定义与布局.

设计原则:
  - Tab 分割三大功能域 (生成 / 编辑 / 导出), 降低认知负担
  - 渐进式披露: 核心参数可见, 高级参数折叠
  - 统一视觉语言: 自定义 Soft 主题 + CSS
  - 左右分栏: 编辑页左预览右画板
"""
from __future__ import annotations

import gradio as gr


# ---------------------------------------------------------------------- #
# 自定义主题
# ---------------------------------------------------------------------- #
_THEME = gr.themes.Soft(
    primary_hue="emerald",
    secondary_hue="cyan",
    neutral_hue="slate",
    spacing_size=gr.themes.sizes.spacing_md,
    radius_size=gr.themes.sizes.radius_md,
    text_size=gr.themes.sizes.text_md,
    font=[gr.themes.GoogleFont("Noto Sans SC"), "ui-sans-serif", "system-ui", "sans-serif"],
)

_CSS = """
.gradio-container { max-width: 1280px !important; margin: 0 auto !important; }
footer { display: none !important; }

/* 顶部标题区 */
.app-header {
    text-align: center;
    padding: 20px 0 10px;
    border-bottom: 1px solid #334155;
    margin-bottom: 10px;
}
.app-header h1 {
    font-size: 1.8em;
    color: #10b981;
    margin: 0;
}
.app-header p {
    color: #64748b;
    font-size: 0.9em;
    margin: 5px 0 0;
}

/* 状态徽章 */
.status-bar {
    display: flex;
    justify-content: center;
    gap: 16px;
    margin-bottom: 12px;
}
.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 14px;
    border-radius: 20px;
    font-size: 0.8em;
    font-weight: 500;
}
.status-badge.ok { background: rgba(16,185,129,0.12); color: #10b981; border: 1px solid rgba(16,185,129,0.3); }
.status-badge.warn { background: rgba(245,158,11,0.12); color: #f59e0b; border: 1px solid rgba(245,158,11,0.3); }
.status-badge.err { background: rgba(239,68,68,0.12); color: #ef4444; border: 1px solid rgba(239,68,68,0.3); }

/* 提示框 */
.tip-box {
    background: rgba(16,185,129,0.06);
    border-left: 3px solid #10b981;
    padding: 8px 14px;
    border-radius: 4px;
    margin: 8px 0;
    font-size: 0.85em;
    color: #94a3b8;
}

/* Tab 样式 */
.tab-label {
    font-size: 1.05em !important;
    font-weight: 600 !important;
}

/* 按钮统一 */
button.primary {
    font-weight: 600 !important;
}
"""


def build_ui(handlers):
    """构建并返回 Gradio Blocks 界面.

    Parameters
    ----------
    handlers : module
        ``ui.handlers`` 模块 (含 handle_* 函数)。
    """
    with gr.Blocks(
        title="FrameForge - AI 视频关键帧微调",
        theme=_THEME,
        css=_CSS,
        analytics_enabled=False,
    ) as demo:
        # ---- 顶部标题 ----
        gr.HTML("""
        <div class="app-header">
            <h1>FrameForge</h1>
            <p>AI 视频关键帧微调工坊 &mdash; 生成、选帧、涂抹、重绘、传播、导出</p>
        </div>
        """)

        # 会话状态
        state = gr.State(handlers.FrameForgeSession())

        # ---- 状态栏 ----
        with gr.Row(elem_classes="status-bar"):
            gpu_box = gr.Textbox(
                label="", interactive=False, value="GPU 检测中...",
                elem_classes="status-badge",
                show_label=False,
                container=False,
                scale=1,
            )
            comfy_box = gr.Textbox(
                label="", interactive=False, value="ComfyUI 检测中...",
                elem_classes="status-badge",
                show_label=False,
                container=False,
                scale=1,
            )

        # ================================================================ #
        #  Tab 1: 生成视频
        # ================================================================ #
        with gr.Tabs():
            with gr.Tab("1  生成视频", elem_classes="tab-label"):
                gr.HTML('<div class="tip-box">输入提示词生成 AI 视频，或切换到"导入视频"上传已有文件。参考图可帮助 i2v 模型理解起始画面。</div>')

                with gr.Row():
                    # 左侧：文本输入 + 参数
                    with gr.Column(scale=3):
                        prompt_in = gr.Textbox(
                            label="提示词",
                            placeholder="一辆红色跑车在山间公路飞驰，电影感，高画质",
                            lines=3,
                            max_lines=5,
                        )

                        with gr.Accordion("基本设置", open=True):
                            with gr.Row():
                                duration_in = gr.Slider(
                                    1, 8, value=4, step=1,
                                    label="时长（秒）",
                                    info="1 秒约 17 帧",
                                )
                                resolution_in = gr.Dropdown(
                                    choices=["832x480", "1280x720", "480x832"],
                                    value="832x480", label="分辨率",
                                    info="横屏 832x480 / 竖屏 480x832",
                                )

                        with gr.Accordion("高级参数", open=False):
                            seed_in = gr.Number(
                                value=-1, label="随机种子",
                                info="-1 表示随机，固定种子可复现结果",
                                precision=0,
                            )

                        generate_btn = gr.Button(
                            "生成视频", variant="primary", size="lg",
                        )

                    # 右侧：参考图
                    with gr.Column(scale=2):
                        ref_image_in = gr.Image(
                            label="参考图（可选）",
                            type="filepath",
                            height=220,
                        )

                # 导入视频
                gr.Markdown("---")
                with gr.Accordion("导入已有视频", open=False):
                    import_video_in = gr.Video(
                        label="拖入视频文件",
                        height=200,
                    )
                    import_hint = gr.Markdown("支持 MP4 / MOV / AVI 等格式")

                gen_status = gr.Markdown("", elem_classes="tip-box")

            # ================================================================ #
            # Tab 2: 编辑帧
            # ================================================================ #
            with gr.Tab("2  编辑帧", elem_classes="tab-label"):
                gr.HTML('<div class="tip-box">在左侧选择关键帧，在右侧画板上涂抹要修改的区域，输入修改描述后点击"应用编辑"。</div>')

                with gr.Row():
                    # 左侧：帧预览 + 时间轴
                    with gr.Column(scale=1):
                        frame_preview = gr.Image(
                            label="当前帧",
                            interactive=False,
                            height=320,
                        )
                        frame_idx_in = gr.Slider(
                            1, 1, value=1, step=1, label="帧索引",
                        )
                        with gr.Row():
                            prev_btn = gr.Button("◀ 上一帧", size="sm")
                            next_btn = gr.Button("下一帧 ▶", size="sm")

                        gr.Markdown("### 时间轴")
                        timeline_gallery = gr.Gallery(
                            label="",
                            columns=6, height=200,
                            show_label=False,
                            object_fit="cover",
                            preview=False,
                        )

                    # 右侧：画板 + 编辑参数
                    with gr.Column(scale=1):
                        sketch_in = gr.ImageEditor(
                            label="画板（涂抹要修改的区域）",
                            type="numpy",
                            brush=gr.Brush(default_size=40, colors=["#ffffff"]),
                            layers=False,
                            height=320,
                        )

                        edit_prompt_in = gr.Textbox(
                            label="编辑描述",
                            placeholder="把红色汽车改成蓝色跑车",
                            lines=2,
                        )

                        with gr.Accordion("编辑参数", open=True):
                            with gr.Row():
                                denoise_in = gr.Slider(
                                    0.0, 1.0, value=0.75, step=0.05,
                                    label="重绘强度",
                                    info="越高改动越大",
                                )
                                controlnet_in = gr.Dropdown(
                                    choices=["canny", "depth"],
                                    value="canny", label="控制类型",
                                )

                            with gr.Accordion("传播设置", open=True):
                                prop_range_in = gr.Slider(
                                    1, 16, value=8, step=1,
                                    label="传播范围（前后 N 帧）",
                                )
                                auto_prop_in = gr.Checkbox(
                                    value=True, label="重绘后自动传播",
                                )
                                use_cn_in = gr.Checkbox(
                                    value=True, label="启用 ControlNet",
                                )

                        with gr.Row():
                            apply_btn = gr.Button(
                                "应用编辑", variant="primary", size="lg",
                            )
                            propagate_btn = gr.Button("仅传播")

                edit_status = gr.Markdown("", elem_classes="tip-box")

            # ================================================================ #
            # Tab 3: 对比与导出
            # ================================================================ #
            with gr.Tab("3  对比与导出", elem_classes="tab-label"):
                gr.HTML('<div class="tip-box">对比修改前后的画面效果，确认无误后导出最终视频。</div>')

                with gr.Row():
                    compare_btn = gr.Button("对比当前帧", size="sm")

                with gr.Row():
                    before_img = gr.Image(
                        label="修改前",
                        interactive=False, height=280,
                    )
                    after_img = gr.Image(
                        label="修改后",
                        interactive=False, height=280,
                    )

                gr.Markdown("---")
                with gr.Row():
                    keep_audio_in = gr.Checkbox(
                        value=True, label="保留原视频音轨",
                    )
                    export_btn = gr.Button(
                        "导出视频", variant="primary", size="lg",
                    )

                export_status = gr.Markdown("", elem_classes="tip-box")
                output_video = gr.Video(label="最终视频", height=320)

        # ------------------------------------------------------------------ #
        #  事件绑定
        # ------------------------------------------------------------------ #
        # GPU / ComfyUI 状态（页面加载时刷新）
        demo.load(handlers.handler_gpu_status, outputs=gpu_box)
        demo.load(handlers.handler_comfyui_status, outputs=comfy_box)

        # ---- Tab 1: 生成 ----
        generate_btn.click(
            handlers.handle_generate,
            inputs=[prompt_in, ref_image_in, duration_in, resolution_in,
                    seed_in, state],
            outputs=[state, gen_status, timeline_gallery, frame_idx_in,
                     frame_preview, sketch_in],
        )
        import_video_in.change(
            handlers.handle_import_video,
            inputs=[import_video_in, state],
            outputs=[state, gen_status, timeline_gallery, frame_idx_in,
                     frame_preview],
        )

        # ---- Tab 2: 帧选择 ----
        frame_idx_in.release(
            handlers.handle_frame_select,
            inputs=[frame_idx_in, state],
            outputs=[state, edit_status, frame_preview, sketch_in],
        )
        prev_btn.click(
            lambda idx, s: handlers.handle_frame_select(max(1, int(idx) - 1), s),
            inputs=[frame_idx_in, state],
            outputs=[state, edit_status, frame_preview, sketch_in],
        ).then(lambda idx: max(1, int(idx) - 1), inputs=frame_idx_in,
               outputs=frame_idx_in)
        next_btn.click(
            lambda idx, s: handlers.handle_frame_select(idx, s),
            inputs=[frame_idx_in, state],
            outputs=[state, edit_status, frame_preview, sketch_in],
        ).then(lambda idx: int(idx) + 1, inputs=frame_idx_in,
               outputs=frame_idx_in)

        # ---- Tab 2: 编辑 ----
        apply_btn.click(
            handlers.handle_apply_edit,
            inputs=[sketch_in, edit_prompt_in, controlnet_in, denoise_in,
                    use_cn_in, prop_range_in, auto_prop_in, state],
            outputs=[state, edit_status, after_img, before_img,
                     frame_preview, timeline_gallery],
        )
        propagate_btn.click(
            handlers.handle_propagate,
            inputs=[prop_range_in, state],
            outputs=[state, edit_status, timeline_gallery],
        )

        # ---- Tab 3: 对比 + 导出 ----
        compare_btn.click(
            handlers.handle_compare,
            inputs=[frame_idx_in, state],
            outputs=[state, before_img, after_img],
        )
        export_btn.click(
            handlers.handle_export,
            inputs=[keep_audio_in, state],
            outputs=[state, export_status, output_video],
        )

    return demo
