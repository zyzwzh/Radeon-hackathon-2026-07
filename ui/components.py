"""Gradio 组件定义与布局.

设计原则:
  - 三步流程清晰可见: 生成 -> 编辑 -> 导出
  - 渐进式披露: 核心参数可见, 高级参数折叠
  - 统一视觉语言: 自定义 Soft 主题 + CSS
  - 左右分栏: 编辑页左预览右画板
"""
from __future__ import annotations

import gradio as gr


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

.app-header { text-align: center; padding: 16px 0 8px; border-bottom: 1px solid #334155; margin-bottom: 8px; }
.app-header h1 { font-size: 1.6em; color: #10b981; margin: 0; }
.app-header p { color: #64748b; font-size: 0.85em; margin: 4px 0 0; }

.status-bar { display: flex; justify-content: center; gap: 12px; margin-bottom: 8px; }
.status-badge { display: inline-flex; align-items: center; gap: 6px; padding: 4px 12px; border-radius: 20px; font-size: 0.8em; font-weight: 500; }
.status-badge.ok { background: rgba(16,185,129,0.12); color: #10b981; border: 1px solid rgba(16,185,129,0.3); }
.status-badge.warn { background: rgba(245,158,11,0.12); color: #f59e0b; border: 1px solid rgba(245,158,11,0.3); }
.status-badge.err { background: rgba(239,68,68,0.12); color: #ef4444; border: 1px solid rgba(239,68,68,0.3); }

.tip-box { background: rgba(16,185,129,0.06); border-left: 3px solid #10b981; padding: 8px 14px; border-radius: 4px; margin: 6px 0; font-size: 0.85em; color: #94a3b8; }
.tab-label { font-size: 1.05em !important; font-weight: 600 !important; }
button.primary { font-weight: 600 !important; }
"""


def build_ui(handlers):
    with gr.Blocks(
        title="FrameForge - AI 视频关键帧微调",
        analytics_enabled=False,
    ) as demo:
        gr.HTML("""
        <div class="app-header">
            <h1>FrameForge</h1>
            <p>AI 视频关键帧微调工坊 &mdash; 生成、选帧、涂抹、重绘、传播、导出</p>
        </div>
        """)

        state = gr.State(handlers.FrameForgeSession())

        # 状态栏
        with gr.Row(elem_classes="status-bar"):
            gpu_box = gr.Textbox(label="", interactive=False, value="GPU 检测中...",
                                 elem_classes="status-badge", show_label=False, container=False, scale=1)
            comfy_box = gr.Textbox(label="", interactive=False, value="ComfyUI 检测中...",
                                   elem_classes="status-badge", show_label=False, container=False, scale=1)

        with gr.Tabs():
            # ==================== Tab 1: 生成 ====================
            with gr.Tab("1  生成视频", elem_classes="tab-label"):
                gr.HTML('<div class="tip-box">输入提示词，点击「生成视频」。生成完成后自动跳到「编辑帧」Tab。</div>')

                with gr.Row():
                    with gr.Column(scale=3):
                        prompt_in = gr.Textbox(
                            label="提示词",
                            placeholder="一辆红色跑车在山间公路飞驰，电影感，高画质",
                            lines=3, max_lines=5,
                        )
                        with gr.Row():
                            duration_in = gr.Slider(1, 8, value=2, step=1, label="时长（秒）",
                                                    info="1 秒约 16 帧")
                            resolution_in = gr.Dropdown(
                                choices=["832x480", "1280x720", "480x832"],
                                value="832x480", label="分辨率",
                                info="横屏 / 竖屏",
                            )
                        with gr.Row():
                            backend_in = gr.Dropdown(
                                choices=["Wan2.1", "MiniMax H3"],
                                value="Wan2.1", label="生成模型",
                                info="Wan2.1: 轻量快速 | H3: 2K+原生音频(需ComfyUI v0.29.2+)",
                            )
                        with gr.Accordion("高级参数", open=True):
                            steps_in = gr.Slider(5, 50, value=15, step=1,
                                                 label="采样步数",
                                                 info="步数越多越精细但越慢。H3 推荐 15-30，Wan2.1 推荐 20-40")
                            seed_in = gr.Number(value=-1, label="随机种子",
                                                info="-1 = 随机", precision=0)
                        generate_btn = gr.Button("生成视频", variant="primary", size="lg")

                    with gr.Column(scale=2):
                        ref_image_in = gr.Image(label="参考图（可选）", type="filepath", height=220)

                gr.Markdown("---")
                with gr.Accordion("导入已有视频", open=False):
                    import_video_in = gr.Video(label="拖入视频文件", height=200)

                gen_status = gr.Markdown("", elem_classes="tip-box")

            # ==================== Tab 2: 编辑 ====================
            with gr.Tab("2  编辑帧", elem_classes="tab-label"):
                gr.HTML('<div class="tip-box">滑动「帧索引」选择关键帧 -> 在右侧区域标注图上点击要修改的区域 -> 输入编辑描述 -> 选择传播模式 -> 点击「应用编辑」。</div>')

                with gr.Row():
                    # 左：帧预览 + 时间轴
                    with gr.Column(scale=1):
                        frame_preview = gr.Image(label="当前帧", interactive=False, height=500)
                        frame_idx_in = gr.Slider(1, 2, value=1, step=1, label="帧索引")
                        with gr.Row():
                            prev_btn = gr.Button("◀ 上一帧", size="sm")
                            next_btn = gr.Button("下一帧 ▶", size="sm")
                        gr.Markdown("### 时间轴")
                        timeline_gallery = gr.Gallery(
                            label="", columns=6, height=180,
                            show_label=False, object_fit="cover", preview=False,
                        )

                    # 右：区域标注 + 编辑参数
                    with gr.Column(scale=1):
                        region_canvas = gr.Image(
                            label="区域标注图（点击选择要编辑的区域）",
                            interactive=True, height=500,
                        )
                        region_info = gr.HTML(value="<p class='tip-box'>请先选择帧</p>")
                        edit_prompt_in = gr.Textbox(
                            label="编辑描述",
                            placeholder="把红色汽车改成蓝色跑车",
                            lines=2,
                        )
                        with gr.Accordion("编辑参数", open=True):
                            with gr.Row():
                                denoise_in = gr.Slider(0.0, 1.0, value=0.75, step=0.05,
                                                      label="重绘强度", info="越高改动越大")
                                controlnet_in = gr.Dropdown(choices=["canny", "depth"],
                                                           value="canny", label="控制类型")
                            with gr.Accordion("传播设置", open=True):
                                prop_mode_in = gr.Radio(
                                    choices=["仅当前帧", "前向传播", "双向传播"],
                                    value="双向传播", label="传播模式",
                                    info="前向传播: 改一帧, 后续帧自动跟随",
                                )
                                prop_range_in = gr.Slider(1, 16, value=8, step=1,
                                                          label="传播范围（帧数）")
                                use_cn_in = gr.Checkbox(value=False, label="启用 ControlNet")
                        with gr.Row():
                            apply_btn = gr.Button("应用编辑", variant="primary", size="lg")
                            propagate_btn = gr.Button("仅传播")

                edit_status = gr.Markdown("", elem_classes="tip-box")

            # ==================== Tab 3: 导出 ====================
            with gr.Tab("3  对比与导出", elem_classes="tab-label"):
                gr.HTML('<div class="tip-box">对比修改前后的画面，确认后点击「导出视频」。</div>')
                with gr.Row():
                    compare_btn = gr.Button("对比当前帧", size="sm")
                with gr.Row():
                    before_img = gr.Image(label="修改前", interactive=False, height=280)
                    after_img = gr.Image(label="修改后", interactive=False, height=280)
                gr.Markdown("---")
                with gr.Row():
                    keep_audio_in = gr.Checkbox(value=True, label="保留原视频音轨")
                    export_btn = gr.Button("导出视频", variant="primary", size="lg")
                export_status = gr.Markdown("", elem_classes="tip-box")
                output_video = gr.Video(label="最终视频", height=320)

        # ==================== 事件绑定 ====================
        demo.load(handlers.handler_gpu_status, outputs=gpu_box)
        demo.load(handlers.handler_comfyui_status, outputs=comfy_box)

        # Tab 1: 生成
        _BACKEND_MAP = {"Wan2.1": "wan21", "MiniMax H3": "minimax_h3"}

        def _generate_wrapper(prompt, ref_img, duration, resolution, seed, backend_label, steps, st):
            backend = _BACKEND_MAP.get(backend_label, "wan21")
            result = handlers.handle_generate(prompt, ref_img, duration, resolution, seed, st, backend=backend, steps=int(steps))
            st, status, gallery, _, frame_preview = result
            max_frames = max(2, st.frame_count)
            return (st, status, gallery,
                    gr.Slider(minimum=1, maximum=max_frames, value=1),
                    frame_preview, region_canvas, region_info)

        generate_btn.click(
            _generate_wrapper,
            inputs=[prompt_in, ref_image_in, duration_in, resolution_in, seed_in, backend_in, steps_in, state],
            outputs=[state, gen_status, timeline_gallery, frame_idx_in, frame_preview, region_canvas, region_info],
            api_name="handle_generate",
        )

        def _import_wrapper(video_file, st):
            result = handlers.handle_import_video(video_file, st)
            st, status, gallery, _, frame_preview = result
            return (st, status, gallery,
                    gr.Slider(minimum=1, maximum=max(2, st.frame_count), value=1),
                    frame_preview, region_canvas, region_info)

        import_video_in.change(
            _import_wrapper,
            inputs=[import_video_in, state],
            outputs=[state, gen_status, timeline_gallery, frame_idx_in, frame_preview, region_canvas, region_info],
            api_name="handle_import_video",
        )

        # Tab 2: 帧选择
        frame_idx_in.release(
            handlers.handle_frame_select,
            inputs=[frame_idx_in, state],
            outputs=[state, edit_status, frame_preview, region_canvas, region_info],
        )

        def _prev_frame(idx, st):
            new_idx = max(1, int(idx) - 1)
            return handlers.handle_frame_select(new_idx, st)

        prev_btn.click(
            _prev_frame,
            inputs=[frame_idx_in, state],
            outputs=[state, edit_status, frame_preview, region_canvas, region_info],
        ).then(lambda idx: max(1, int(idx) - 1), inputs=frame_idx_in, outputs=frame_idx_in)

        def _next_frame(idx, st):
            new_idx = int(idx) + 1
            return handlers.handle_frame_select(new_idx, st)

        next_btn.click(
            _next_frame,
            inputs=[frame_idx_in, state],
            outputs=[state, edit_status, frame_preview, region_canvas, region_info],
        ).then(lambda idx: int(idx) + 1, inputs=frame_idx_in, outputs=frame_idx_in)

        # Tab 2: 编辑
        _PROP_MAP = {"仅当前帧": "none", "前向传播": "forward", "双向传播": "bidirectional"}

        def _apply_wrapper(edit_prompt, controlnet, denoise, use_cn, prop_range, prop_mode_label, st):
            prop_mode = _PROP_MAP.get(prop_mode_label, "bidirectional")
            auto_prop = prop_mode != "none"
            return handlers.handle_apply_edit(edit_prompt, controlnet, denoise, use_cn, prop_range, auto_prop, prop_mode, st)

        apply_btn.click(
            _apply_wrapper,
            inputs=[edit_prompt_in, controlnet_in, denoise_in,
                    use_cn_in, prop_range_in, prop_mode_in, state],
            outputs=[state, edit_status, after_img, before_img,
                     frame_preview, timeline_gallery],
        )
        region_canvas.select(
            handlers.handle_region_click,
            inputs=[state],
            outputs=[state, region_canvas, region_info],
        )
        propagate_btn.click(
            handlers.handle_propagate,
            inputs=[prop_range_in, state],
            outputs=[state, edit_status, timeline_gallery],
        )

        # Tab 3: 对比 + 导出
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
