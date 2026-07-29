"""Gradio 组件定义与布局.

按照开发方案 5.2 节构建单页布局:
  Step 1 生成/导入  |  Step 2 选帧编辑  |  时间轴  |  Step 3 对比导出
"""
from __future__ import annotations

import gradio as gr


def build_ui(handlers):
    """构建并返回 Gradio Blocks 界面.

    Parameters
    ----------
    handlers : module
        ``ui.handlers`` 模块 (含 handle_* 函数)。
    """
    with gr.Blocks(
        title="FrameForge - AI 视频关键帧微调工坊",
        theme=gr.themes.Soft(),
        css=_CSS,
    ) as demo:
        gr.Markdown("# FrameForge — AI 视频关键帧微调工坊")
        gr.Markdown("> 像修图一样修视频:生成、选帧、涂抹、重绘、传播、导出。")

        # 会话状态
        state = gr.State(handlers.FrameForgeSession())

        # ---- 顶部状态条 ----
        with gr.Row():
            gpu_box = gr.Textbox(label="GPU", interactive=False,
                                 value="", every=5)
            comfy_box = gr.Textbox(label="后端", interactive=False,
                                   value="", every=10)

        # ---- Step 1: 生成 / 导入 ----
        with gr.Accordion("Step 1 · 生成 / 导入视频", open=True):
            with gr.Row():
                with gr.Column(scale=3):
                    prompt_in = gr.Textbox(
                        label="提示词",
                        placeholder="例如: 一辆红色跑车在山间公路飞驰, 电影感, 高画质",
                        lines=2,
                    )
                    with gr.Row():
                        duration_in = gr.Slider(
                            1, 8, value=4, step=1, label="时长(秒)"
                        )
                        resolution_in = gr.Dropdown(
                            choices=["832x480", "1280x720", "480x832"],
                            value="832x480", label="分辨率",
                        )
                        seed_in = gr.Number(
                            value=-1, label="种子(-1随机)", precision=0,
                        )
                    generate_btn = gr.Button("生成视频", variant="primary")
                with gr.Column(scale=2):
                    ref_image_in = gr.Image(
                        label="参考图(可选)", type="filepath",
                        height=180,
                    )
                    gr.Markdown("**或导入已有视频:**")
                    import_video_in = gr.Video(label="导入视频", height=180)

        gen_status = gr.Markdown("")

        # ---- Step 2: 选帧编辑 ----
        with gr.Accordion("Step 2 · 选帧编辑", open=True):
            with gr.Row():
                with gr.Column(scale=1):
                    frame_preview = gr.Image(
                        label="当前帧", interactive=False, height=300,
                    )
                    frame_idx_in = gr.Slider(
                        1, 1, value=1, step=1, label="帧索引",
                    )
                    with gr.Row():
                        prev_btn = gr.Button("◀ 上一帧", size="sm")
                        next_btn = gr.Button("下一帧 ▶", size="sm")
                with gr.Column(scale=1):
                    sketch_in = gr.ImageEditor(
                        label="画板 (涂抹要编辑的区域)",
                        type="numpy",
                        brush=gr.Brush(default_size=40, colors=["#ffffff"]),
                        layers=False,
                        height=300,
                    )

            with gr.Row():
                edit_prompt_in = gr.Textbox(
                    label="编辑提示词",
                    placeholder="例如: 把红色汽车改成蓝色跑车",
                    lines=1,
                )
            with gr.Row():
                controlnet_in = gr.Dropdown(
                    choices=["canny", "depth"], value="canny",
                    label="控制类型",
                )
                denoise_in = gr.Slider(
                    0.0, 1.0, value=0.75, step=0.05,
                    label="重绘强度 (denoise)",
                )
                use_cn_in = gr.Checkbox(value=True, label="启用 ControlNet")
                prop_range_in = gr.Slider(
                    1, 16, value=8, step=1, label="传播范围(前后N帧)",
                )
                auto_prop_in = gr.Checkbox(
                    value=True, label="重绘后自动传播",
                )
            with gr.Row():
                apply_btn = gr.Button("应用编辑", variant="primary")
                propagate_btn = gr.Button("仅传播(用上次编辑)")

            edit_status = gr.Markdown("")

        # ---- 时间轴 ----
        with gr.Accordion("时间轴", open=True):
            timeline_gallery = gr.Gallery(
                label="帧缩略图 (edited/prop/low! 标记)",
                columns=8, height=220, show_label=True,
                object_fit="cover",
            )

        # ---- Step 3: 对比与导出 ----
        with gr.Accordion("Step 3 · 对比与导出", open=True):
            with gr.Row():
                compare_btn = gr.Button("对比当前帧", size="sm")
                before_img = gr.Image(label="修改前", interactive=False,
                                      height=260)
                after_img = gr.Image(label="修改后", interactive=False,
                                     height=260)
            with gr.Row():
                keep_audio_in = gr.Checkbox(value=True, label="保留原音轨")
                export_btn = gr.Button("导出视频", variant="primary")
            export_status = gr.Markdown("")
            output_video = gr.Video(label="最终视频", height=300)

        # ------------------------------------------------------------------ #
        # 事件绑定
        # ------------------------------------------------------------------ #
        # GPU / ComfyUI 状态
        demo.load(handlers.handler_gpu_status, outputs=gpu_box)
        demo.load(handlers.handler_comfyui_status, outputs=comfy_box)

        # Step 1
        generate_btn.click(
            handlers.handle_generate,
            inputs=[prompt_in, ref_image_in, duration_in, resolution_in,
                    seed_in, state],
            outputs=[state, gen_status, timeline_gallery, frame_idx_in,
                     frame_preview, sketch_in],
        )
        # 导入视频
        import_video_in.change(
            handlers.handle_import_video,
            inputs=[import_video_in, state],
            outputs=[state, gen_status, timeline_gallery, frame_idx_in,
                     frame_preview],
        )

        # 帧滑块 / 上下帧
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
            lambda idx, s: handlers.handle_frame_select(
                idx, s),  # 上限在 handler 内 clamp
            inputs=[frame_idx_in, state],
            outputs=[state, edit_status, frame_preview, sketch_in],
        ).then(lambda idx: int(idx) + 1, inputs=frame_idx_in,
               outputs=frame_idx_in)

        # Step 2: 应用编辑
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

        # Step 3: 对比 + 导出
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


_CSS = """
.gradio-container { max-width: 1400px !important; }
footer { display: none !important; }
"""
