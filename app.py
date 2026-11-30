"""Local Vietnamese reconstruction review workflow."""
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import ImageDraw
import streamlit as st

from data.preprocessing import load_image
from data.synthetic_generator import generate
from exporters.docx_exporter import export_docx
from exporters.pdf_exporter import export_pdf
from pipeline import reconstruct
from schemas import DocumentIR


def annotated_page(path, page):
    image = load_image(path)
    draw = ImageDraw.Draw(image)
    for block in page.blocks:
        color = "#B45309" if block.uncertain else "#1E3A5F"
        coords = (block.box.x1, block.box.y1, block.box.x2, block.box.y2)
        draw.rectangle(coords, outline=color, width=max(2, image.width // 350))
        draw.text((block.box.x1, max(0, block.box.y1 - 11)), str(block.order + 1), fill=color)
    return image


def present_result(state):
    ir = state["ir"]
    st.header("Kiểm tra kết quả")
    if ir.mode == "synthetic-demo":
        st.info("Bản mẫu tổng hợp dùng nhãn fixture để kiểm tra luồng xuất.")
    if ir.warnings:
        with st.expander("Cảnh báo xử lý"):
            for warning in ir.warnings:
                st.text(warning)
    page_ids = [page.source_id for page in ir.pages]
    chosen = st.multiselect("Thứ tự xuất trang",
                            page_ids, default=page_ids, format_func=lambda i: f"Ảnh {i + 1}",
                            key=f"order-{state['sequence']}",
                            help="Bỏ chọn rồi thêm lại để đổi thứ tự. Mỗi ảnh cần xuất hiện một lần.")
    if len(chosen) != len(page_ids):
        st.warning("Chọn đủ số trang trước khi xuất.")
    pages = {page.source_id: page for page in ir.pages}
    left, right = st.columns(2, gap="large")
    with left:
        selected = st.selectbox("Ảnh đang xem", page_ids, format_func=lambda i: f"Ảnh {i + 1}",
                                key=f"preview-{state['sequence']}")
        page = pages[selected]
        show_layout = st.checkbox("Hiện vùng layout", value=True)
        st.image(annotated_page(state["paths"][selected], page) if show_layout
                 else load_image(state["paths"][selected]), caption=f"Ảnh nguồn {selected + 1}", width="stretch")
    with right:
        st.subheader("Văn bản nhận dạng")
        for block in sorted(page.blocks, key=lambda item: item.order):
            if block.text:
                st.text(block.text)
            if block.cells:
                st.table([{"Hàng": c.row + 1, "Cột": c.column + 1, "Văn bản": c.text} for c in block.cells])
        uncertain = [block for block in page.blocks if block.uncertain]
        if uncertain:
            with st.expander(f"Cần kiểm tra {len(uncertain)} vùng", expanded=True):
                for block in uncertain:
                    st.text(f"Vùng {block.order + 1} · {block.label} · {block.text}")
                    for hypothesis in block.hypotheses[:3]:
                        st.text(f"{hypothesis.confidence:.0%}  {hypothesis.text}")
    st.header("Xuất tài liệu")
    fmt, mode = st.columns(2)
    with fmt:
        output_format = st.radio("Định dạng", ["DOCX", "PDF"], horizontal=True)
    with mode:
        style = st.radio("Chế độ", ["Giữ định dạng nguồn", "Ưu tiên chỉnh sửa"], horizontal=True)
    if st.button("Chuẩn bị tệp", disabled=len(chosen) != len(page_ids)):
        arranged = [pages[index].model_copy(update={"position": position}) for position, index in enumerate(chosen)]
        reordered = DocumentIR.model_validate({**ir.model_dump(), "pages": arranged})
        suffix = "." + output_format.lower()
        dest = Path(state["directory"].name) / ("tai-lieu" + suffix)
        export = export_docx if output_format == "DOCX" else export_pdf
        try:
            export(reordered, dest, "fidelity" if style == "Giữ định dạng nguồn" else "editable")
        except (OSError, ValueError) as exc:
            st.error(f"Xuất tệp thất bại. {exc}")
        else:
            mime = ("application/vnd.openxmlformats-officedocument.wordprocessingml.document" if output_format == "DOCX"
                    else "application/pdf")
            st.download_button(f"Tải {output_format}", dest.read_bytes(), file_name=dest.name, mime=mime)


def main():
    st.set_page_config(page_title="VN-Doc2Docx", layout="wide")
    st.title("VN-Doc2Docx")
    st.caption("Tái dựng tài liệu tiếng Việt trên máy này")
    method = st.radio("Nguồn xử lý", ["Ảnh của tôi", "Mẫu tổng hợp"], horizontal=True)
    uploads, checkpoints, local_ai, allow = [], {}, None, False
    if method == "Ảnh của tôi":
        uploads = st.file_uploader("Ảnh trang tài liệu", type=["png", "jpg", "jpeg", "tif", "tiff", "webp"],
                                   accept_multiple_files=True)
        with st.expander("Checkpoint và tuỳ chọn mô hình", expanded=True):
            for task in ("layout", "ocr", "order"):
                checkpoints[task] = st.text_input(f"Checkpoint {task}",
                                                  value=f"checkpoints/{task}/improved/best.pt", key=task)
            allow = st.checkbox("Cho phép checkpoint huấn luyện bằng dữ liệu tổng hợp")
            if st.checkbox("Bật đánh giá ngữ cảnh cục bộ"):
                url = st.text_input("Endpoint loopback", value="http://127.0.0.1:11434/api/generate")
                model = st.text_input("Tên mô hình cục bộ")
                local_ai = {"endpoint": url, "model": model}
    if st.button("Tái dựng tài liệu", type="primary", disabled=method == "Ảnh của tôi" and not uploads):
        directory = TemporaryDirectory(prefix="vn-doc2docx-")
        root = Path(directory.name)
        try:
            with st.spinner("Đang xử lý layout, văn bản và thứ tự trang…"):
                if method == "Mẫu tổng hợp":
                    generate(root / "synthetic", documents=3)
                    paths = [root / "synthetic/doc-000" / f"page-{i}.png" for i in (2, 1)]
                    ir = reconstruct(paths, demo_manifest=root / "synthetic/demo.json")
                else:
                    paths = []
                    for i, uploaded in enumerate(uploads):
                        destination = root / f"input-{i}{Path(uploaded.name).suffix.lower()}"
                        destination.write_bytes(uploaded.getvalue())
                        paths.append(destination)
                    ir = reconstruct(paths, checkpoints, allow_synthetic_checkpoints=allow,
                                     asset_dir=root / "assets", local_ai=local_ai)
            old = st.session_state.get("result")
            if old:
                old["directory"].cleanup()
            st.session_state["result"] = {"ir": ir, "paths": paths, "directory": directory,
                                          "sequence": 0 if old is None else old["sequence"] + 1}
        except (OSError, ValueError, RuntimeError) as exc:
            directory.cleanup()
            st.error(f"Không thể tái dựng. {exc}")
    if "result" in st.session_state:
        present_result(st.session_state["result"])


if __name__ == "__main__":
    main()
