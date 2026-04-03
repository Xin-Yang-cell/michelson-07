import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib import gridspec
import io
import warnings
import math
from datetime import datetime
from PIL import ImageDraw, ImageFont, Image
import pandas as pd

# 忽略警告
warnings.filterwarnings('ignore')

# 中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Micro Hei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.switch_backend('Agg')

# ===================== 常量定义 =====================
DEFAULT_H = 20.0
DEFAULT_WL = "红光 (650 nm)"
wave_dict = {
    "红光 (650 nm)": 650e-9,
    "绿光 (532 nm)": 532e-9,
    "蓝光 (473 nm)": 473e-9,
    "黄光 (589.3 nm)": 589.3e-9
}
k = 50

# 固定记录条纹点（8组）
RECORD_N = [0, 50, 100, 150, 200, 250, 300, 350]


# ===================== 核心计算：正确迈克尔逊干涉 =====================
@st.cache_data(show_spinner=False, ttl=3600)
def calculate_data(k, h, lamd):
    N = 200
    hi = 400e-3
    h1 = h * 1e-9

    x = np.linspace(-250e-3, 250e-3, N)
    y = np.linspace(-250e-3, 250e-3, N)
    X, Y = np.meshgrid(x, y)

    r2 = np.sqrt(X ** 2 + Y ** 2)
    theta = np.arctan(r2 / hi)

    di = lamd + k * lamd / 2 + h1
    delta = 2 * di * np.cos(theta)
    phi = 2 * np.pi * delta / lamd
    I = 4 * 10 * np.cos(phi / 2) ** 2
    I = I / np.max(I)

    if lamd == 650e-9:
        cmap = 'Reds'
    elif lamd == 532e-9:
        cmap = 'Greens'
    elif lamd == 473e-9:
        cmap = 'Blues'
    elif lamd == 589.3e-9:
        cmap = 'YlOrBr'
    else:
        cmap = 'Reds'
    return I, cmap


# ===================== 绘图函数 =====================
def plot_interference(I, cmap, h):
    try:
        fig = plt.figure(figsize=(13, 6), dpi=100)
        gs = gridspec.GridSpec(1, 2, width_ratios=[1, 1.2])

        ax1 = fig.add_subplot(gs[0])
        ax1.set_aspect('equal')
        h2 = h * 1e-2
        if h > 300:
            h2 = 300e-2

        ax1.plot([-6, 6], [18, 18], '-g', lw=2)
        ax1.plot([20, 20], [-8, 4], '-g', lw=2)
        ax1.plot([-6, 6], [22 + h2, 22 + h2], '--g', lw=2)
        ax1.text(10, 15, "M1", fontsize=12, color='g')
        ax1.text(10, 21 + h2, "M2'", fontsize=12, color='g')
        ax1.text(18, 5, "M2", fontsize=12, color='g')
        ax1.plot([-4, 4], [-6, 2], '-k', lw=2)
        ax1.plot([4, 12], [-6, 2], '-k', lw=2)
        ax1.plot([0, 0], [-22, 18], '-r', lw=1)
        ax1.plot([-20, 20], [-2, -2], '-r', lw=0.7)
        ax1.set_ylim(-28, 28)
        ax1.set_xlim(-28, 28)
        ax1.set_facecolor('lightgray')
        ax1.set_xticks([])
        ax1.set_yticks([])
        ax1.set_title('原理图')

        ax2 = fig.add_subplot(gs[1])
        ax2.imshow(I, cmap=cmap, extent=[-10, 10, -10, 10], origin='lower')
        ax2.yaxis.set_major_locator(ticker.MultipleLocator(5))
        ax2.set_title("迈克尔逊干涉")
        ax2.grid(alpha=0.3)

        plt.tight_layout(pad=2)
        return fig
    except Exception as e:
        st.error(f"绘图失败：{str(e)}")
        return plt.figure(figsize=(13, 6), dpi=100)


# ===================== 水印 =====================
def add_watermark(img, k, h, wl):
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    line1 = f"实验日期：{now}"
    line2 = f"K={k}  h={h:.1f}nm  {wl}"
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("simhei.ttf", 26)
    except:
        font = ImageFont.load_default(size=26)
    draw.text((20, img.height - 65), line1, fill=(255, 0, 0), font=font)
    draw.text((20, img.height - 30), line2, fill=(255, 0, 0), font=font)
    return img


# ===================== 误差分析 =====================
def error_analysis(k, h_data, lamd_val, wl):
    delta_h = 10.0
    delta_lamd = 1.0
    N_measure = 8
    k_factor = 2

    h_measure = np.array(h_data)
    lamd_measure = np.full(N_measure, lamd_val * 1e9)

    h_mean = round(np.mean(h_measure), 2)
    lamd_mean = round(np.mean(lamd_measure), 2)

    h_std = round(np.std(h_measure, ddof=1), 4)
    lamd_std = round(np.std(lamd_measure, ddof=1), 4)

    uA_h = round(h_std / math.sqrt(N_measure), 4)
    uA_lamd = round(lamd_std / math.sqrt(N_measure), 4)

    uB_h = round(delta_h / math.sqrt(3), 4)
    uB_lamd = round(delta_lamd / math.sqrt(3), 4)

    uC_h = round(math.hypot(uA_h, uB_h), 4)
    uC_lamd = round(math.hypot(uA_lamd, uB_lamd), 4)

    U_h = round(k_factor * uC_h, 2)
    U_lamd = round(k_factor * uC_lamd, 2)

    h_result = f"{h_mean} ± {U_h} nm"
    lamd_result = f"{lamd_mean} ± {U_lamd} nm"

    return {
        "测量参数": [f"空气膜厚度h (nm)", f"波长λ (nm)"],
        "重复测量数据": [h_measure.round(2).tolist(), lamd_measure.round(2).tolist()],
        "测量均值": [h_mean, lamd_mean],
        "A类不确定度": [uA_h, uA_lamd],
        "B类不确定度": [uB_h, uB_lamd],
        "合成标准不确定度": [uC_h, uC_lamd],
        "扩展不确定度(U,k=2)": [U_h, U_lamd],
        "测量结果": [h_result, lamd_result]
    }


# ===================== 主程序 =====================
def main():
    st.set_page_config(page_title="迈克尔逊干涉实验", page_icon="🔬", layout="wide")
    st.markdown('🔬 迈克尔逊干涉实验仿真：明纹条件: 2d·cosθ = Kλ；暗纹条件: 2d·cosθ = (2K+1)λ/2（K=1,2…）',
                unsafe_allow_html=True)
    col_left, col_right = st.columns([3, 1])

    # 初始化状态（强制0点有数据）
    if 'initialized' not in st.session_state:
        st.session_state.mode = 'demo'
        st.session_state.h = DEFAULT_H
        st.session_state.wl = DEFAULT_WL
        st.session_state.fringe_count = 0
        st.session_state.simulation_data = []
        st.session_state.record_list = []
        # 初始化pos_data，0点强制为DEFAULT_H
        st.session_state.pos_data = {n: None for n in RECORD_N}
        st.session_state.pos_data[0] = DEFAULT_H
        st.session_state.initialized = True

    # 波长切换时，自动更新0点位置（避免波长切换后0点错位）
    if st.session_state.wl != DEFAULT_WL:
        lam_val_nm = wave_dict[st.session_state.wl] * 1e9
        st.session_state.pos_data[0] = DEFAULT_H

    with col_right:
        st.markdown("### 实验控制&参数")

        col_demo, col_reset_demo = st.columns(2)
        with col_demo:
            if st.button("演示模式", use_container_width=True,
                         type="primary" if st.session_state.mode == 'demo' else "secondary"):
                st.session_state.mode = 'demo'
                st.session_state.h = DEFAULT_H
                st.session_state.wl = DEFAULT_WL
                st.session_state.fringe_count = 0
                st.session_state.simulation_data = []
                st.session_state.record_list = []
                st.session_state.pos_data = {n: None for n in RECORD_N}
                st.session_state.pos_data[0] = DEFAULT_H
                st.rerun()
        with col_reset_demo:
            if st.button("演示重置", use_container_width=True):
                st.session_state.mode = 'demo'
                st.session_state.h = DEFAULT_H
                st.session_state.wl = DEFAULT_WL
                st.session_state.fringe_count = 0
                st.session_state.simulation_data = []
                st.session_state.record_list = []
                st.session_state.pos_data = {n: None for n in RECORD_N}
                st.session_state.pos_data[0] = DEFAULT_H
                if 'error_result' in st.session_state:
                    del st.session_state.error_result
                st.rerun()

        st.markdown("#### 空气膜厚度")
        h = st.number_input(
            "", min_value=10.0, max_value=5000.0,
            value=st.session_state.h, step=10.0,
            label_visibility="collapsed", key="h_main"
        )
        if abs(h - st.session_state.h) > 0.1:
            st.session_state.h = h
            st.rerun()

        st.markdown("#### 波长")
        wl = st.selectbox(
            "", list(wave_dict.keys()),
            index=list(wave_dict.keys()).index(st.session_state.wl),
            label_visibility="collapsed", key="wl_main"
        )
        if wl != st.session_state.wl:
            st.session_state.wl = wl
            st.rerun()

        st.markdown("#### 演示结果导出")
        col_png, col_gif = st.columns(2)
        with col_png:
            if st.button("导出PNG", use_container_width=True):
                I, cmap = calculate_data(k, st.session_state.h, wave_dict[st.session_state.wl])
                fig_temp = plot_interference(I, cmap, st.session_state.h)
                buf = io.BytesIO()
                fig_temp.savefig(buf, format='png', bbox_inches='tight', dpi=130)
                buf.seek(0)
                img = Image.open(buf).convert("RGB")
                img = add_watermark(img, k, st.session_state.h, st.session_state.wl)
                o = io.BytesIO()
                img.save(o, format='PNG')
                st.download_button("⬇️ 下载", o.getvalue(), file_name=f"干涉_{k}_{st.session_state.h:.0f}nm.png",
                                   mime="image/png",
                                   use_container_width=True)
                plt.close(fig_temp)

        with col_gif:
            try:
                import imageio
                if st.button("生成GIF", use_container_width=True):
                    lamd_val = wave_dict[st.session_state.wl]
                    with st.spinner("生成中..."):
                        frames = []
                        hs = np.linspace(20, 200, 15)
                        for hi in hs:
                            fi, cmapi = calculate_data(k, hi, lamd_val)
                            fg = plot_interference(fi, cmapi, hi)
                            b = io.BytesIO()
                            fg.savefig(b, format='png', bbox_inches='tight', dpi=100)
                            b.seek(0)
                            im = Image.open(b).convert("RGB")
                            im = add_watermark(im, k, hi, st.session_state.wl)
                            frames.append(im)
                            plt.close(fg)
                        bg = io.BytesIO()
                        imageio.mimsave(bg, frames, format='GIF', duration=0.4)
                        st.download_button("⬇️ 下载GIF", bg.getvalue(), file_name=f"动画_{k}.gif", mime="image/gif",
                                           use_container_width=True)
            except:
                pass

        st.markdown("#### 实验操作")
        col_start, col_reset_sim = st.columns(2)
        with col_start:
            if st.button("开始实验", use_container_width=True,
                         type="primary" if st.session_state.mode == 'sim' else "secondary"):
                st.session_state.mode = 'sim'
                st.session_state.h = DEFAULT_H
                st.session_state.wl = DEFAULT_WL
                st.session_state.fringe_count = 0
                st.session_state.simulation_data = []
                st.session_state.record_list = []
                st.session_state.pos_data = {n: None for n in RECORD_N}
                st.session_state.pos_data[0] = DEFAULT_H
                st.rerun()
        with col_reset_sim:
            if st.button("实验重置", use_container_width=True):
                st.session_state.simulation_data = []
                st.session_state.h = DEFAULT_H
                st.session_state.fringe_count = 0
                st.session_state.record_list = []
                st.session_state.pos_data = {n: None for n in RECORD_N}
                st.session_state.pos_data[0] = DEFAULT_H
                if 'error_result' in st.session_state:
                    del st.session_state.error_result
                st.rerun()

        col_btn, col_val = st.columns([0.6, 0.4])
        with col_btn:
            lam_val_nm = wave_dict[st.session_state.wl] * 1e9
            delta_h_per_fringe = lam_val_nm / 2.0  # 1条条纹的厚度变化

            if st.button("➕ 10条纹", use_container_width=True):
                if st.session_state.mode == 'sim':
                    # 正确：一次加10条，厚度也加10倍
                    old_count = st.session_state.fringe_count
                    st.session_state.fringe_count += 10
                    add_total = delta_h_per_fringe * 10
                    st.session_state.h += add_total

                    # 自动补全中间所有RECORD_N节点的位置
                    for n in RECORD_N:
                        if old_count < n <= st.session_state.fringe_count:
                            # 计算该节点对应的厚度
                            delta_n = n - old_count
                            node_h = st.session_state.h - (st.session_state.fringe_count - n) * delta_h_per_fringe
                            st.session_state.pos_data[n] = round(node_h, 3)

                    # 50条记录（保留逻辑，不显示）
                    n = st.session_state.fringe_count
                    if n % 50 == 0:
                        st.session_state.record_list.append({
                            "条纹数": n,
                            "空气膜厚度h(nm)": round(st.session_state.h, 2)
                        })
                    st.rerun()
        with col_val:
            st.markdown(f"""
                <div style='height:3rem; display:flex; align-items:center; justify-content:center; font-size:1rem;'>
                总数：{st.session_state.fringe_count} 条
                </div>
            """, unsafe_allow_html=True)

        st.markdown("#### 空气膜厚度设定")
        h_set = st.number_input(
            "", min_value=10.0, max_value=5000.0,
            value=st.session_state.h, step=10.0,
            label_visibility="collapsed", key="h_set"
        )
        if abs(h_set - st.session_state.h) > 0.1:
            st.session_state.h = h_set
            st.rerun()

        st.markdown("#### 波长设定")
        wl_set = st.selectbox(
            "", list(wave_dict.keys()),
            index=list(wave_dict.keys()).index(st.session_state.wl),
            label_visibility="collapsed", key="wl_set"
        )
        if wl_set != st.session_state.wl:
            st.session_state.wl = wl_set
            st.rerun()

        st.markdown("#### 实验数据导出")
        if len(st.session_state.simulation_data) == 8:
            if st.button("导出实验数据", use_container_width=True):
                res = st.session_state.error_result
                df = pd.DataFrame({
                    "项目": ["空气膜厚度h(nm)", "波长λ(nm)"],
                    "8组测量数据": [str(res["重复测量数据"][0]), f'{wave_dict[st.session_state.wl] * 1e9:.2f}'],
                    "测量平均值": [res["测量均值"][0], res["测量均值"][1]],
                    "A类不确定度": [res["A类不确定度"][0], res["A类不确定度"][1]],
                    "B类不确定度": [res["B类不确定度"][0], res["B类不确定度"][1]],
                    "合成不确定度": [res["合成标准不确定度"][0], res["合成标准不确定度"][1]],
                    "扩展不确定度(k=2)": [res["扩展不确定度(U,k=2)"][0], res["扩展不确定度(U,k=2)"][1]],
                    "最终测量结果": [res["测量结果"][0], res["测量结果"][1]]
                })
                output = io.BytesIO()
                with pd.ExcelWriter(output, engine='openpyxl') as writer:
                    df.to_excel(writer, sheet_name="误差分析结果", index=False)
                output.seek(0)
                st.download_button(
                    label="📥 下载Excel文件",
                    data=output,
                    file_name="迈克尔逊干涉实验误差分析表.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True
                )
        else:
            st.info("需要完成8组实验数据后可导出")

    with col_left:
        I_final, cmap_final = calculate_data(k, st.session_state.h, wave_dict[st.session_state.wl])
        fig_final = plot_interference(I_final, cmap_final, st.session_state.h)
        st.pyplot(fig_final, use_container_width=True)
        plt.close(fig_final)

    # ===================== 1:1复刻手绘版横向表头表格 =====================
    st.markdown("---")
    st.subheader("📊 实验数据与不确定度")

    lambda_nominal = wave_dict[st.session_state.wl] * 1e9
    pos_data = st.session_state.pos_data
    all_full = all(v is not None for v in pos_data.values())

    # 手绘版表头（横向）
    header = [
        "波长", "实验数据", "A类不确定度", "B类不确定度",
        "合成不确定度", "测量结果(波长测量值)", "相对误差"
    ]
    # 第一行数据（对应手绘第一行：红光、620nm、条纹数）
    row1 = [
        f"{st.session_state.wl.split(' ')[0]}\n{lambda_nominal:.1f} nm",
        f"条纹/个：{'、'.join([str(x) for x in RECORD_N])}",
        "", "", "", "", ""
    ]
    # 第二行数据（对应手绘第二行：实际位置）
    pos_str = "、".join([f"{v:.3f}" if v is not None else "——" for v in pos_data.values()])
    row2 = [
        "",
        f"实际位置/nm：{pos_str}",
        "", "", "", "", ""
    ]
    # 第三行数据（不确定度&结果，满8组后填充）
    if not all_full:
        row3 = [
            "",
            "",
            "—— 数据未满，暂不计算 ——",
            "—— 数据未满，暂不计算 ——",
            "—— 数据未满，暂不计算 ——",
            "—— 数据未满，暂不计算 ——",
            "—— 数据未满，暂不计算 ——"
        ]
    else:
        Ls = np.array(list(pos_data.values()))
        Ns = np.array(RECORD_N)
        dN = np.diff(Ns)
        dL = np.diff(Ls)
        lambda_calc = 2 * dL / dN
        lam_avg = np.mean(lambda_calc)
        uA = np.std(lambda_calc, ddof=1) / np.sqrt(len(lambda_calc))
        uB = 0.5 / np.sqrt(3)
        uc = np.sqrt(uA ** 2 + uB ** 2)
        rel_err = abs(lam_avg - lambda_nominal) / lambda_nominal * 100

        row3 = [
            "",
            "",
            f"{uA:.4f} nm",
            f"{uB:.4f} nm",
            f"{uc:.4f} nm",
            f"{lam_avg:.2f} nm",
            f"{rel_err:.2f} %"
        ]

    # 组装DataFrame（完全对齐手绘横向表头+纵向数据）
    df_table = pd.DataFrame(
        [row1, row2, row3],
        columns=header
    )

    # 渲染左右贯通的大表格
    st.dataframe(df_table, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()