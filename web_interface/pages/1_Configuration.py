import streamlit as st
import yaml
import os
import shutil
from datetime import datetime

st.set_page_config(page_title="Configuration", page_icon="⚙️", layout="wide")

CONFIG_PATH = "config.yaml"

def load_config():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r") as f:
            return yaml.safe_load(f)
    return {}

def save_config(config_data, backup=True):
    if backup and os.path.exists(CONFIG_PATH):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = f"{CONFIG_PATH}.{timestamp}.bak"
        shutil.copy2(CONFIG_PATH, backup_path)
        st.toast(f"Backup created: {backup_path}", icon="💾")
    
    with open(CONFIG_PATH, "w") as f:
        yaml.safe_dump(config_data, f, sort_keys=False)
    st.success("Configuration saved successfully!")

st.title("⚙️ Configuration Editor")

config = load_config()

if not config:
    st.error(f"Could not load {CONFIG_PATH}. Make sure it exists in the root directory.")
    st.stop()

with st.form("config_form"):
    st.subheader("General Settings")
    col1, col2 = st.columns(2)
    
    with col1:
        new_run_id = st.text_input("Run ID", value=config.get("run_id", ""))
        new_data_root = st.text_input("Data Root", value=config.get("data_root", ""))
        
    with col2:
        new_work_root = st.text_input("Work Root", value=config.get("work_root", ""))
        new_device = st.selectbox("Device", ["auto", "cuda", "mps", "cpu"], index=["auto", "cuda", "mps", "cpu"].index(config.get("train", {}).get("device", "auto")))

    st.divider()
    
    st.subheader("Training Hyperparameters")
    
    train_config = config.get("train", {})
    
    tc1, tc2, tc3 = st.columns(3)
    with tc1:
        new_epochs = st.number_input("Epochs", min_value=1, value=train_config.get("epochs", 10))
        new_batch_size = st.number_input("Batch Size", min_value=1, value=train_config.get("batch_size", 4))
    
    with tc2:
        new_lr = st.text_input("Learning Rate", value=str(train_config.get("lr", 1.0e-4)))
        new_model = st.selectbox("Model", ["unet", "unetpp", "deeplabv3p", "transunet"], index=["unet", "unetpp", "deeplabv3p", "transunet"].index(train_config.get("model", "unet")) if train_config.get("model", "unet") in ["unet", "unetpp", "deeplabv3p", "transunet"] else 0)

    with tc3:
        new_encoder = st.text_input("Encoder", value=train_config.get("encoder_name", "resnet34"))
        new_early_stop = st.checkbox("Early Stopping", value=train_config.get("early_stop_enabled", False))

    st.divider()
    
    st.subheader("Splits")
    splits = config.get("splits", {})
    
    # Gather all known case IDs to populate the dropdown options
    # 1. From the 'cases' definitions in config
    defined_cases = [c.get("case_id") for c in config.get("cases", []) if isinstance(c, dict)]
    # 2. From existing splits (in case a case is used but not defined in 'cases' list)
    current_train = splits.get("train", [])
    current_val = splits.get("val", [])
    current_test = splits.get("test", [])
    
    # 3. From filesystem (using CURRENTLY edited run_id/work_root)
    fs_cases = []
    # Resolve work_root if relative
    wr = new_work_root
    if not os.path.isabs(wr):
        wr = os.path.abspath(wr)
        
    run_dir_path = os.path.join(wr, new_run_id)
    if os.path.exists(run_dir_path):
         fs_cases = [d for d in os.listdir(run_dir_path) if os.path.isdir(os.path.join(run_dir_path, d)) and d.startswith("case")]
    
    # DEBUG
    st.warning(f"Debug: Checking path: {run_dir_path}")
    st.warning(f"Debug: Exists: {os.path.exists(run_dir_path)}")
    if os.path.exists(run_dir_path):
        st.warning(f"Debug: Found items: {os.listdir(run_dir_path)}")
    st.warning(f"Debug: fs_cases: {fs_cases}")


    # Combine and sort unique IDs
    all_options = sorted(list(set(defined_cases + fs_cases + current_train + current_val + current_test)))

    sc1, sc2, sc3 = st.columns(3)
    
    with sc1:
        train_cases = st.multiselect("Train Cases", options=all_options, default=current_train)
    with sc2:
        val_cases = st.multiselect("Val Cases", options=all_options, default=current_val)
    with sc3:
        test_cases = st.multiselect("Test Cases", options=all_options, default=current_test)

    submitted = st.form_submit_button("Save Configuration", type="primary")

    if submitted:
        # Update config dict
        config["run_id"] = new_run_id
        config["data_root"] = new_data_root
        config["work_root"] = new_work_root
        
        if "train" not in config: config["train"] = {}
        config["train"]["device"] = new_device
        config["train"]["epochs"] = new_epochs
        config["train"]["batch_size"] = new_batch_size
        config["train"]["lr"] = float(new_lr)
        config["train"]["model"] = new_model
        config["train"]["encoder_name"] = new_encoder
        config["train"]["early_stop_enabled"] = new_early_stop
        
        if "splits" not in config: config["splits"] = {}
        config["splits"]["train"] = train_cases
        config["splits"]["val"] = val_cases
        config["splits"]["test"] = test_cases
        
        save_config(config, backup=False)

st.info("Note: Saving will overwrite the existing config file.")
