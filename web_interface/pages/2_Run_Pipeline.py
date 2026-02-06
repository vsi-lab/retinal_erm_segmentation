import streamlit as st
import subprocess
import os
import yaml
import sys

st.set_page_config(page_title="Run Pipeline", page_icon="🚀", layout="wide")

st.title("🚀 Run Pipeline")

def load_config():
    if os.path.exists("config.yaml"):
        with open("config.yaml", "r") as f:
            return yaml.safe_load(f)
    return {}

config = load_config()
# all_cases will be defined after run selection


# --- Sidebar: Command Selection ---
st.sidebar.header("Global Settings")

# 1. Locate Work Root
work_root = config.get("work_root", "work_dir")
if not os.path.isabs(work_root):
    work_root = os.path.abspath(work_root)

# 2. Dynamic Run Selection
runs = []
if os.path.exists(work_root):
    runs = sorted([d for d in os.listdir(work_root) if os.path.isdir(os.path.join(work_root, d)) and d.startswith("run")], reverse=True)

default_run_index = 0
config_run_id = config.get("run_id", "")
if config_run_id and config_run_id in runs:
    default_run_index = runs.index(config_run_id)

selected_run_id = st.sidebar.selectbox("Select Run ID", runs, index=default_run_index) if runs else st.sidebar.text_input("Run ID", config_run_id)

st.sidebar.divider()

# 3. Dynamic Case Selection
# Get cases from config
config_cases = [c['case_id'] for c in config.get('cases', [])]
# Get cases from file system for the selected run
fs_cases = []
run_path = os.path.join(work_root, selected_run_id)
if os.path.exists(run_path):
    fs_cases = [d for d in os.listdir(run_path) if os.path.isdir(os.path.join(run_path, d)) and d.startswith("case")]

# Merge and Sort
# Merge and Sort
all_cases = sorted(list(set(config_cases + fs_cases)))

st.sidebar.header("Pipeline Step")
mode = st.sidebar.radio(
    "Select Mode",
    [
        "0. Project Organization",
        "1. Setup & Ingestion", 
        "2. Preprocessing", 
        "3. Training & Evaluation", 
        "4. Other Utilities"
    ]
)

# --- Main Content ---

st.info(f"Active Mode: **{mode}**")

cmd_to_run = []
extra_args = []
python_executable = sys.executable

if mode == "0. Project Organization":
    st.markdown("Run `tools/organize_dataset.py` to structure raw data.")
    if st.button("Run Organization Script", type="primary"):
        cmd_to_run = [python_executable, "tools/organize_dataset.py"]

elif mode == "1. Setup & Ingestion":
    # extract, dedup
    step = st.selectbox("Step", ["extract", "dedup"])
    
    target_case = st.multiselect("Select Case(s)", all_cases, default=[all_cases[0]] if all_cases else [])
    
    if st.button(f"Run {step}", type="primary"):
        if not target_case:
            st.error("Please select at least one case.")
        else:
            st.warning("Running batch command sequentially...")
            for case in target_case:
                 cmd_to_run.append([python_executable, "pipeline.py", "--config", "config.yaml", "--cmd", step, "--case", case, "--run_id", selected_run_id])

elif mode == "2. Preprocessing":
    # maskcrop, resize, binmask
    action = st.selectbox("Action", ["maskcrop", "resize", "binmask"])
    
    # All these take case arguments
    target_case = st.multiselect("Select Case(s)", all_cases, default=[all_cases[0]] if all_cases else [])

    if st.button(f"Run {action}", type="primary"):
         if not target_case:
            st.error("Please select at least one case.")
         else:
            for case in target_case:
                cmd_to_run.append([python_executable, "pipeline.py", "--config", "config.yaml", "--cmd", action, "--case", case, "--run_id", selected_run_id])

elif mode == "3. Training & Evaluation":
    # split, train, eval
    sub_mode = st.radio("Action", ["Generate Splits", "Train Model", "Evaluate"])
    
    if sub_mode == "Generate Splits":
        st.write("Creates train.txt, val.txt, test.txt based on config.")
        if st.button("Run Split", type="primary"):
            cmd_to_run = [[python_executable, "pipeline.py", "--config", "config.yaml", "--cmd", "split", "--run_id", selected_run_id]]

    elif sub_mode == "Train Model":
        st.write("Starts the training loop.")
        
        # Optional Model Selection
        model_opts = ["Use Config Default", "deeplabv3p", "unetpp", "unet", "fpn", "linknet", "manet", "pspnet", "pan", "segformer_b0", "segformer_b1", "segformer_b2", "segformer_b3", "segformer_b4", "segformer_b5"]
        selected_model = st.selectbox("Model Architecture (Optional)", model_opts)
        
        if st.button("Start Training", type="primary"):
            base_cmd = [python_executable, "pipeline.py", "--config", "config.yaml", "--cmd", "train", "--run_id", selected_run_id]
            if selected_model != "Use Config Default":
                base_cmd.extend(["--model", selected_model])
            
            cmd_to_run = [base_cmd]

    elif sub_mode == "Evaluate":
        st.write("Evaluate a checkpoint on the Test split.")
        
        # Dynamic Split Selection
        splits_dir = os.path.join(work_root, selected_run_id, "splits")
        available_splits = []
        if os.path.isdir(splits_dir):
            available_splits = [f.replace(".txt", "") for f in os.listdir(splits_dir) if f.endswith(".txt")]
        
        if not available_splits:
            available_splits = ["train", "val", "test"]
            
        selected_split = st.selectbox("Select Split", available_splits, index=available_splits.index("test") if "test" in available_splits else 0)

        # Optional Model Selection for correct architecture loading
        model_opts = ["Use Config Default", "deeplabv3p", "unetpp", "unet", "fpn", "linknet", "manet", "pspnet", "pan", "segformer_b0", "segformer_b1", "segformer_b2", "segformer_b3", "segformer_b4", "segformer_b5"]
        selected_model = st.selectbox("Model Architecture", model_opts)
        
        # Determine default checkpont path
        model_name_for_path = "deeplabv3p" # Default in config
        if selected_model != "Use Config Default":
            model_name_for_path = selected_model
            
        default_ckpt = f"work_dir/{selected_run_id}/training/{model_name_for_path}/ckpts/best.pt"
        ckpt_path = st.text_input("Checkpoint Path (relative to project root)", default_ckpt)
        
        if st.button("Run Evaluation", type="primary"):
            cmd = [python_executable, "pipeline.py", "--config", "config.yaml", "--cmd", "eval", "--ckpt", ckpt_path, "--run_id", selected_run_id, "--split", selected_split]
            if selected_model != "Use Config Default":
                cmd.extend(["--model", selected_model])
            cmd_to_run = [cmd]

elif mode == "4. Other Utilities":
    # preview_augs, previews
    action = st.selectbox("Utility", ["preview_augs", "previews"])
    
    target_case = st.multiselect("Select Case(s)", all_cases, default=[all_cases[0]] if all_cases else [])
    
    if st.button(f"Run {action}", type="primary"):
        if not target_case:
            st.error("Please select at least one case.")
        else:
             for case in target_case:
                 cmd_to_run.append([python_executable, "pipeline.py", "--config", "config.yaml", "--cmd", action, "--case", case, "--run_id", selected_run_id])


# --- Execution ---

if cmd_to_run:
    # If it's a list of lists, it's a batch execution
    # If it's a single list (from Setup), wrap it.
    if isinstance(cmd_to_run[0], str):
        cmd_to_run = [cmd_to_run]

    output_container = st.container()
    
    with output_container:
        for cmd in cmd_to_run:
            cmd_str = " ".join(cmd)
            st.caption(f"Executing: `{cmd_str}`")
            
            with st.status(f"Running {cmd[3] if len(cmd)>3 else 'Script'}...", expanded=True) as status:
                try:
                    process = subprocess.Popen(
                        cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        bufsize=1,
                        cwd=os.getcwd()
                    )
                    
                    log_area = st.empty()
                    full_log = ""
                    
                    for line in iter(process.stdout.readline, ''):
                        full_log += line
                        log_area.code(full_log[-2000:], language="bash") # streaming tail
                    
                    process.stdout.close()
                    return_code = process.wait()
                    
                    if return_code == 0:
                        status.update(label="Complete!", state="complete", expanded=False)
                        st.success("Command finished successfully.")
                    else:
                        status.update(label="Failed!", state="error", expanded=True)
                        st.error(f"Command failed with exit code {return_code}")
                
                except Exception as e:
                    st.error(f"An error occurred: {e}")
