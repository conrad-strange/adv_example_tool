import io
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional

import numpy as np
import torch
from PIL import Image
import streamlit as st
import hashlib
import random
import os


# 保證導入頂層模塊
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from project.model.models import build_model
from project.attacks.runner import build_attack


def setup_device():
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def set_seeds(seed: int = 0):
    import torch.backends.cudnn as cudnn
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False

# 固定隨機性以提升可重現性
set_seeds(0)


def preprocess_image(img: Image.Image, model_name: str) -> torch.Tensor:
    m = model_name.lower()
    if m == "lenet":
        # 使用 LANCZOS 插值縮放到最終尺寸
        img = img.convert("L").resize((28, 28), resample=Image.LANCZOS)
        arr = np.array(img, dtype=np.float32) / 255.0
        arr = arr[None, None, :, :]
        return torch.from_numpy(arr)
    else:
        # 使用 LANCZOS 插值縮放到最終尺寸
        img = img.convert("RGB").resize((32, 32), resample=Image.LANCZOS)
        arr = np.array(img, dtype=np.float32) / 255.0
        arr = arr.transpose(2, 0, 1)
        arr = arr[None, :, :, :]
        return torch.from_numpy(arr)


def tensor_to_image(t: torch.Tensor, model_name: str) -> Image.Image:
    t = t.detach().cpu().clamp(0.0, 1.0)
    if model_name.lower() == "lenet":
        arr = (t.squeeze(0).squeeze(0).numpy() * 255.0).astype(np.uint8)
        return Image.fromarray(arr, mode="L")
    else:
        arr = (t.squeeze(0).numpy().transpose(1, 2, 0) * 255.0).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")


def bytes_from_image(img: Image.Image, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


@st.cache_resource(show_spinner=False)
def get_model(model_name: str, dataset: str, num_classes: int, device_str: str, weight_path: Optional[str] = None):
    device_local = torch.device(device_str)
    m = build_model(model_name, dataset, num_classes=num_classes).to(device_local)
    m.eval()
    # 嘗試載入權重（若提供）
    if weight_path:
        try:
            state = torch.load(weight_path, map_location=device_local)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            m.load_state_dict(state, strict=False)
        except Exception:
            # 若載入失敗，保留隨機初始化
            pass
    return m


def find_weight_path(model_name: str, dataset: str) -> str | None:
    # 預設權重檔位置：ROOT_DIR/weights/
    weights_dir = ROOT_DIR / "weights"
    candidates = []
    name = (model_name or "").lower()
    ds = (dataset or "").lower()
    if name == "lenet" or ds == "mnist":
        candidates = [
            weights_dir / "mnist_lenet.pt",
            weights_dir / "mnist_lenet.pth",
            weights_dir / "lenet_mnist.pt",
        ]
    elif name == "resnet18" or ds == "cifar10":
        candidates = [
            weights_dir / "cifar10_resnet18.pt",
            weights_dir / "cifar10_resnet18.pth",
            weights_dir / "resnet18_cifar10.pt",
        ]
    for p in candidates:
        if os.path.isfile(p):
            return str(p)
    return None


st.set_page_config(page_title="對抗樣本生成演示", layout="wide")

# 首頁與開始按鈕
if "started" not in st.session_state:
    st.session_state.started = False

st.title("對抗樣本生成演示")
st.caption("選擇模型與攻擊方法，上傳圖片並生成對抗樣本。暫不包含任何防禦或對抗訓練。")

if not st.session_state.started:
    # 擴大按鈕尺寸（約四倍），僅影響常規按鈕，不影響下載按鈕
    st.markdown(
        """
        <style>
        div.stButton > button {
            padding: 1.2rem 2.4rem; /* 加大內邊距 */
            font-size: 2rem;       /* 放大字體 */
            border-radius: 0.6rem; /* 柔化圓角 */
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    # 讓「開始」貼近頁面中線右側，並與「主頁面」同一行
    header_left, header_right = st.columns([1, 1])
    with header_left:
        st.markdown("### 主頁面")
    with header_right:
        if st.button("開始", type="primary", use_container_width=True):
            st.session_state.started = True
    st.markdown("""
    本工具支持：
    - 模型選擇（MNIST: LeNet；CIFAR-10: ResNet18）
    - 攻擊方法（FGSM / PGD）
    - 上傳圖片（PNG/JPG），自動轉換到對應模型的輸入尺寸
    - 生成對抗樣本並預覽/下載
    """)
    with st.expander("說明指南", expanded=True):
        st.info("白盒攻擊需要模型提供梯度與任務定義；模型同時決定輸入規格與預處理，影響 eps 尺度與攻擊效果。")
        st.subheader("核心概念")
        st.markdown(
            """
            - 攻擊依賴模型的損失梯度（如 FGSM/PGD 沿損失對輸入的梯度符號方向）。
            - 模型決定輸入規格（灰度/彩色、尺寸）與預處理；這會影響 `eps` 的有效範圍。
            - 模型定義任務與損失（如 10 類分類與交叉熵），並在無標籤時提供乾淨預測作為標籤。
            """
        )
        st.subheader("為什麼『只選攻擊』不夠")
        st.markdown(
            """
            - 若後台固定一個模型（如 ResNet18-CIFAR10），用戶確實可僅選攻擊與參數；但結果只對該模型保證有效。
            - 對其他模型是否有效取決於可轉移性；目前支持的是白盒攻擊（FGSM/PGD），必須依賴目標模型的梯度。
            """
        )
        st.subheader("本工具中的配合方式（用戶視角）")
        st.markdown(
            """
            - 選擇模型（LeNet→MNIST；ResNet18→CIFAR10）：
              - 自動套用正確的圖片預處理與尺寸；
              - 定義分類任務與損失，使攻擊可計算梯度；
              - 未提供標籤時，使用模型的乾淨預測作為標籤。
            - 選擇攻擊（FGSM/PGD）：
              - 設定擾動強度 `eps`（L∞ 上限）；PGD 額外設 `steps`（迭代次數，步長默認 `eps/steps`）；
              - FGSM 為單步，UI 固定 `steps=1`；PGD 多步，通常更強。
            """
        )
        st.subheader("如何讓體驗更『只選攻擊』")
        st.markdown(
            """
            - 快速模式：預設一個場景（如 CIFAR10+ResNet18），用戶只選攻擊與參數；提示此樣本面向預設模型生成。
            - 自動模式：根據圖片尺寸/通道推斷模型（28×28→LeNet；32×32RGB→ResNet18），用戶仍只需選攻擊。
            - 高級模式：顯示模型/權重/目標類（支援 targeted 攻擊）等完整控制。
            """
        )
        st.subheader("選擇建議與參數")
        st.markdown(
            """
            - 想要對接真實系統：選用你線上的模型與權重，再設置攻擊與參數。
            - 快速測試：以 FGSM 作基準（`eps` 取小且不顯眼），再用 PGD 提升強度（常見 `steps=10~40`，步長約 `eps/steps`）。
            - `eps` 需匹配預處理尺度：若輸入已歸一化到 `[0,1]`，`eps=0.03~0.1` 常見；若做均值/方差標準化，應換算或視覺檢查。
            """
        )
        st.caption("提示：本工具暫不包含防禦或對抗訓練，重點在攻擊生成與可視化。")
    st.stop()

# 主要功能頁面
st.sidebar.title("導航")
section = st.sidebar.radio("正在瀏覽：", [
    "說明指南",
    "選擇模型",
    "選擇攻擊",
    "上傳圖片",
    "生成與預覽",
])

# 狀態存儲
model_name = st.session_state.get("model_name", "lenet")
attack_name = st.session_state.get("attack_name", "fgsm")
eps = st.session_state.get("eps", 0.2)
steps = st.session_state.get("steps", 10)
label_val = st.session_state.get("label_val", "")
uploaded = st.session_state.get("uploaded", None)

if section == "選擇模型":
    st.header("選擇模型")
    st.write("""
    - LeNet（MNIST）：輸入為灰度 `28×28`，適合手寫數字分類演示。
    - ResNet18（CIFAR-10）：輸入為 RGB `32×32`，適合彩色物體分類演示。
    模型影響輸入預處理與最終分類類別數（均為 10 類）。
    """)
    model_name = st.selectbox("模型", ["lenet", "resnet18"], index=["lenet", "resnet18"].index(model_name))
    st.session_state.model_name = model_name
    st.success(f"已選擇模型：{model_name}")

elif section == "選擇攻擊":
    st.header("選擇攻擊方法")
    st.write("""
    - FGSM：一次梯度符號步，速度快；`eps` 控制擾動上限（`L∞` 範數）。
    - PGD：多步迭代梯度，通常更強；`steps` 為迭代次數，步長默認為 `eps/steps`。
    - `eps` 越大，擾動越強、可見性越高、攻擊成功率通常越高。
    """)
    attack_name = st.selectbox("攻擊", ["fgsm", "pgd"], index=["fgsm", "pgd"].index(attack_name))
    # eps 單位切換（0~1 或 /255）
    eps_unit = st.session_state.get("eps_unit", "0~1")
    col1, col2, col3 = st.columns(3)
    with col1:
        eps_unit = st.radio("eps 單位", ["0~1", "/255"], index=["0~1", "/255"].index(eps_unit))
    with col2:
        if eps_unit == "0~1":
            eps = st.slider("eps（0.0~1.0）", min_value=0.0, max_value=1.0, value=float(eps), step=0.01)
        else:
            eps = st.slider("eps（x/255）", min_value=0, max_value=255, value=int(eps if eps <= 255 else 8), step=1)
    with col3:
        if attack_name == "pgd":
            steps = st.number_input("steps（PGD步數）", min_value=1, value=int(steps))
        else:
            steps = 1
            st.caption("FGSM 為單步攻擊，steps 固定為 1")
    label_val = st.text_input("可選標籤（0-9；留空則用模型預測）", value=str(label_val))
    st.session_state.attack_name = attack_name
    st.session_state.eps = eps
    st.session_state.eps_unit = eps_unit
    st.session_state.steps = steps
    st.session_state.label_val = label_val
    # 顯示雙單位提示
    if eps_unit == "/255":
        eps_real = float(eps) / 255.0
        eps_desc = f"{eps}/255 ≈ {eps_real:.4f}"
    else:
        eps_real = float(eps)
        eps_desc = f"{eps_real:.4f}"
    if attack_name == "pgd":
        st.success(f"攻擊：{attack_name}，eps={eps_desc}, steps={steps}")
    else:
        st.success(f"攻擊：{attack_name}，eps={eps_desc}（steps 固定為 1）")

elif section == "上傳圖片":
    st.header("上傳圖片")
    st.write("""
    支持 PNG/JPG。系統會根據所選模型自動：
    - MNIST/LeNet：轉為灰度並縮放至 `28×28`；像素歸一化到 `[0,1]`。
    - CIFAR10/ResNet18：轉為 RGB 並縮放至 `32×32`；像素歸一化到 `[0,1]`。
    """)
    # 顯示最終輸入尺寸與插值方式
    if model_name.lower() == "lenet":
        final_size = (28, 28)
        channels = "灰度"
    else:
        final_size = (32, 32)
        channels = "RGB"
    st.info(f"最終輸入尺寸：{final_size[0]}×{final_size[1]}，通道：{channels}，縮放插值：LANCZOS")
    uploaded = st.file_uploader("選擇圖片文件", type=["png", "jpg", "jpeg"], accept_multiple_files=False)
    st.session_state.uploaded = uploaded
    if uploaded is not None:
        st.image(uploaded, caption="已上傳圖片預覽", use_container_width=True)
        st.success("圖片已上傳：將按上述最終尺寸與 LANCZOS 插值處理")

elif section == "生成與預覽":
    st.header("生成與預覽")
    st.write("""
    將使用當前所選模型與攻擊方法生成對抗樣本，展示原圖與對抗圖以及模型預測。
    若未提供標籤，則以模型的乾淨預測作為標籤。
    """)

    if uploaded is None:
        st.warning("請先在『上傳圖片』步驟選擇圖片。")
    else:
        # 讀取圖像原始 bytes 以作為結果緩存鍵的一部分
        try:
            img_bytes = uploaded.getvalue()
        except Exception:
            img_bytes = uploaded.read()

        img = Image.open(io.BytesIO(img_bytes))
        x = preprocess_image(img, model_name)
        device = setup_device()
        num_classes = 10
        dataset = "mnist" if model_name == "lenet" else "cifar10"
        # 嘗試查找並載入權重
        weight_path = find_weight_path(model_name, dataset)
        if weight_path:
            st.success(f"已載入權重：{os.path.basename(weight_path)}")
        else:
            st.warning("未找到權重檔，使用未訓練的隨機權重。請將權重放入 weights/ 目錄。")
        # 依據單位換算內部 eps（[0,1]）
        eps_unit = st.session_state.get("eps_unit", "0~1")
        eps_display = st.session_state.get("eps", 0.2)
        eps_internal = float(eps_display) if eps_unit == "0~1" else float(eps_display) / 255.0

        # 構建結果緩存鍵（模型/攻擊/參數/標籤/圖片內容）
        digest = hashlib.sha256(img_bytes).hexdigest()
        provisional_label = -1
        cache_key = f"{model_name}|{attack_name}|{eps_internal:.8f}|{int(steps)}|{provisional_label}|{digest}"
        if "result_cache" not in st.session_state:
            st.session_state.result_cache = {}
        result_cache = st.session_state.result_cache

        # 獲取模型（緩存）
        model = get_model(model_name, dataset, num_classes, str(device), weight_path)

        # 計算乾淨預測與最終標籤
        x_dev = x.to(device)
        with torch.no_grad():
            pred_clean = model(x_dev).argmax(dim=1).item()
        try:
            y_val = int(label_val) if str(label_val).strip() != "" else pred_clean
        except Exception:
            y_val = pred_clean

        # 用實際標籤重建鍵
        cache_key = f"{model_name}|{attack_name}|{eps_internal:.8f}|{int(steps)}|{int(y_val)}|{digest}"

        if cache_key not in result_cache:
            # 攻擊生成
            try:
                attack = build_attack(attack_name, model, eps=float(eps_internal), steps=int(steps))
            except Exception as e:
                st.error(f"攻擊初始化失敗：{e}。請確保已安裝 torchattacks。")
                st.stop()
            y = torch.tensor([y_val], device=device)
            adv_x = attack(x_dev, y)
            with torch.no_grad():
                pred_adv = model(adv_x).argmax(dim=1).item()

            # 準備顯示資源（CPU/影像/熱力圖）
            input_img = tensor_to_image(x, model_name)
            adv_img = tensor_to_image(adv_x, model_name)
            input_bytes = bytes_from_image(input_img)
            adv_bytes = bytes_from_image(adv_img)

            delta = (adv_x - x_dev).detach().cpu().abs()
            if model_name.lower() == "lenet":
                heat = delta.squeeze(0).squeeze(0).numpy()
            else:
                heat = delta.mean(dim=1).squeeze(0).numpy()
            maxv = float(heat.max()) if heat.size > 0 else 0.0
            heat_norm = (heat / maxv).astype(np.float32) if maxv > 0 else heat.astype(np.float32)

            result_cache[cache_key] = {
                "pred_clean": int(pred_clean),
                "pred_adv": int(pred_adv),
                "input_bytes": input_bytes,
                "adv_bytes": adv_bytes,
                "heat_norm": heat_norm,
            }

        # 讀取緩存並顯示
        res = result_cache[cache_key]
        colA, colB = st.columns(2)
        with colA:
            st.subheader("原始圖片")
            st.image(res["input_bytes"], use_container_width=True)
            st.metric("乾淨預測", f"{res['pred_clean']}")
            st.download_button("下載原圖", data=res["input_bytes"], file_name="input.png")
        with colB:
            st.subheader("對抗圖片")
            st.image(res["adv_bytes"], use_container_width=True)
            st.metric("對抗預測", f"{res['pred_adv']}")
            st.download_button("下載對抗樣本", data=res["adv_bytes"], file_name="adv.png")

        # 擾動熱力圖視覺選項（從緩存讀取，不觸發重算）
        show_heat = st.checkbox("顯示擾動熱力圖", value=True)
        if show_heat:
            palette = st.radio("配色方案", ["灰度", "偽彩色"], index=0)
            heat_norm = res["heat_norm"]
            if palette == "偽彩色":
                try:
                    import matplotlib.pyplot as plt
                    fig = plt.figure(figsize=(3, 3))
                    plt.axis('off')
                    plt.imshow(heat_norm, cmap='magma')
                    st.pyplot(fig)
                except Exception:
                    st.warning("未安裝 matplotlib，已改用灰度顯示。")
                    st.image(heat_norm, clamp=True, caption="擾動熱力圖（灰度）")
                
        st.divider()
        colC, colD = st.columns([1, 1])
        with colC:
            if st.button("重新上傳（清除緩存）", help="清除當前結果並返回重新上傳圖片"):
                # 清除當前結果緩存與已上傳圖片，並重新載入頁面
                try:
                    st.session_state.result_cache = {}
                except Exception:
                    pass
                st.session_state.uploaded = None
                st.success("已清除緩存，請回到『上傳圖片』重新選擇檔案。")
                try:
                    # Streamlit 新舊版本兼容：優先使用新 API，退回舊 API
                    import streamlit as st_local
                    if hasattr(st_local, "rerun"):
                        st_local.rerun()
                    else:
                        st.experimental_rerun()
                except Exception:
                    # 若重載失敗，留在當前頁面，使用者可手動點左側『上傳圖片』
                    st.info("請點擊左側『上傳圖片』重新選擇。")
            else:
                st.image(heat_norm, clamp=True, caption="擾動熱力圖（灰度）")
            # 說明與補充（正式表述）
            st.caption(
                "說明：熱力圖反映每像素擾動幅度（|x_adv - x|）的可視化；其常用於顯示每個像素或像素區域上擾動 δ 的強度（幅度）或重要性，從而直觀看到模型被『哪裡』修改得最多/最敏感。"
            )
            st.caption(
                "補充：若上傳圖片不屬於本工具提供的標準數據集，無需關注預測數字的語義；對於非定向攻擊，只需關注『乾淨預測』與『對抗預測』是否一致（一致→未成功，不一致→成功）。"
            )

elif section == "說明指南":
    st.header("說明指南")
    st.info("白盒攻擊需要模型提供梯度與任務定義；模型同時決定輸入規格與預處理，影響 eps 尺度與攻擊效果。")

    st.subheader("核心概念")
    st.markdown(
        """
        - 攻擊依賴模型的損失梯度（如 FGSM/PGD 沿損失對輸入的梯度符號方向）。
        - 模型決定輸入規格（灰度/彩色、尺寸）與預處理；這會影響 `eps` 的有效範圍。
        - 模型定義任務與損失（如 10 類分類與交叉熵），並在無標籤時提供乾淨預測作為標籤。
        """
    )

    st.subheader("為什麼『只選攻擊』不夠")
    st.markdown(
        """
        - 若後台固定一個模型（如 ResNet18-CIFAR10），用戶確實可僅選攻擊與參數；但結果只對該模型保證有效。
        - 對其他模型是否有效取決於可轉移性；目前支持的是白盒攻擊（FGSM/PGD），必須依賴目標模型的梯度。
        """
    )

    st.subheader("本工具中的配合方式（用戶視角）")
    st.markdown(
        """
        - 選擇模型（LeNet→MNIST；ResNet18→CIFAR10）：
          - 自動套用正確的圖片預處理與尺寸；
          - 定義分類任務與損失，使攻擊可計算梯度；
          - 未提供標籤時，使用模型的乾淨預測作為標籤。
        - 選擇攻擊（FGSM/PGD）：
          - 設定擾動強度 `eps`（L∞ 上限）；PGD 額外設 `steps`（迭代次數，步長默認 `eps/steps`）；
          - FGSM 為單步，UI 固定 `steps=1`；PGD 多步，通常更強。
        """
    )

    st.subheader("如何讓體驗更『只選攻擊』")
    st.markdown(
        """
        - 快速模式：預設一個場景（如 CIFAR10+ResNet18），用戶只選攻擊與參數；提示此樣本面向預設模型生成。
        - 自動模式：根據圖片尺寸/通道推斷模型（28×28→LeNet；32×32RGB→ResNet18），用戶仍只需選攻擊。
        - 高級模式：顯示模型/權重/目標類（支援 targeted 攻擊）等完整控制。
        """
    )

    st.subheader("選擇建議與參數")
    st.markdown(
        """
        - 想要對接真實系統：選用你線上的模型與權重，再設置攻擊與參數。
        - 快速測試：以 FGSM 作基準（`eps` 取小且不顯眼），再用 PGD 提升強度（常見 `steps=10~40`，步長約 `eps/steps`）。
        - `eps` 需匹配預處理尺度：若輸入已歸一化到 `[0,1]`，`eps=0.03~0.1` 常見；若做均值/方差標準化，應換算或視覺檢查。
        """
    )

    st.caption("提示：本工具暫不包含防禦或對抗訓練，重點在攻擊生成與可視化。")