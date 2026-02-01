import streamlit as st
import os
import yaml
import json
import pandas as pd

st.set_page_config(page_title="Model Comparison", page_icon="📊", layout="wide")

st.title("📊 Model Comparison")

def load_config():
    if os.path.exists("config.yaml"):
        with open("config.yaml", "r") as f:
            return yaml.safe_load(f)
    return {}

config = load_config()

# 1. Locate Work Root
work_root = config.get("work_root", "work_dir")
if not os.path.isabs(work_root):
    work_root = os.path.abspath(work_root)

if not os.path.exists(work_root):
    st.error(f"Work Root does not exist: `{work_root}`")
    st.stop()

# 2. Select Run
runs = sorted([d for d in os.listdir(work_root) if os.path.isdir(os.path.join(work_root, d)) and d.startswith("run")], reverse=True)
if not runs:
    st.warning(f"No runs found in `{work_root}`.")
    st.stop()

selected_run = st.sidebar.selectbox("Select Run", runs)
run_path = os.path.join(work_root, selected_run)

# 3. Scan for Evaluations
eval_root = os.path.join(run_path, "eval")
if not os.path.isdir(eval_root):
    st.warning(f"No 'eval' folder found in `{selected_run}`. Run evaluation first.")
    st.stop()

# Models are subfolders in eval/
models = [d for d in os.listdir(eval_root) if os.path.isdir(os.path.join(eval_root, d))]
if not models:
    st.warning("No model evaluations found.")
    st.stop()

st.write(f"Found evaluations for **{len(models)}** models in `{selected_run}`.")

# 4. Aggregate Metrics
ids = []
metrics_data = []

for m in models:
    m_path = os.path.join(eval_root, m)
    json_path = os.path.join(m_path, "metrics.json")
    
    if os.path.isfile(json_path):
        try:
            with open(json_path, "r") as f:
                data = json.load(f)
            
            # Extract key metrics
            row = {
                "Model": m,
                "Mean Dice (All Cases)": data.get("all_frames", {}).get("mean_dice", 0.0),
                "Mean Dice (Present Only)": data.get("present_only", {}).get("mean_dice"),
                "mDice (mmseg)": data.get("mmseg", {}).get("mDice_fg"),
                "mIoU (mmseg)": data.get("mmseg", {}).get("mIoU_fg"),
            }
            
            # Add per-class dice if available
            per_class = data.get("all_frames", {}).get("per_class_dice", {})
            for k, v in per_class.items():
                row[f"Dice {k}"] = v
                
            metrics_data.append(row)
        except Exception as e:
            st.error(f"Error reading metrics for {m}: {e}")

if metrics_data:
    df = pd.DataFrame(metrics_data)
    
    # Format floats
    numeric_cols = df.select_dtypes(include=['float']).columns
    
    st.dataframe(
        df.style.highlight_max(axis=0, subset=numeric_cols, color='lightgreen')
        .format("{:.4f}", subset=numeric_cols),
        use_container_width=True
    )
    
    st.markdown("### Best Performing Models")
    
    # Simple best logic
    if "Mean Dice (All Cases)" in df.columns:
        best_dice = df.loc[df["Mean Dice (All Cases)"].idxmax()]
        st.success(f"🏆 Best Mean Dice (All Cases): **{best_dice['Model']}** ({best_dice['Mean Dice (All Cases)']:.4f})")

    if "Mean Dice (Present Only)" in df.columns:
        # Handle NaN potentially?
        # df["Mean Dice (Present Only)"] = df["Mean Dice (Present Only)"].fillna(-1)
        valid_present = df.dropna(subset=["Mean Dice (Present Only)"])
        if not valid_present.empty:
            best_present = valid_present.loc[valid_present["Mean Dice (Present Only)"].idxmax()]
            st.success(f"🏆 Best Mean Dice (Present Only): **{best_present['Model']}** ({best_present['Mean Dice (Present Only)']:.4f})")

else:
    st.info("No valid metrics.json files found.")
