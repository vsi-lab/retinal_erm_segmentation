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
all_cases = [c['case_id'] for c in config.get('cases', [])]

# --- Sidebar: Command Selection ---
st.sidebar.header("Pipeline Step")
mode = st.sidebar.radio(
    "Select Mode",
    ["0. Setup (Organize)", "1. Data Prep", "2. Annotator Previews", "3. Preprocessing", "4. Training", "5. Evaluation"]
)

# --- Main Content ---

st.info(f"Active Mode: **{mode}**")

cmd_to_run = []
extra_args = []
python_executable = sys.executable

if mode == "0. Setup (Organize)":
    st.markdown("Run `tools/organize_dataset.py` to structure raw data.")
    if st.button("Run Organization Script", type="primary"):
        cmd_to_run = [python_executable, "tools/organize_dataset.py"]

elif mode == "1. Data Prep":
    step = st.selectbox("Step", ["extract", "dedup"])
    
    target_case = st.multiselect("Select Case(s)", all_cases, default=[all_cases[0]] if all_cases else [])
    
    if st.button(f"Run {step}", type="primary"):
        if not target_case:
            st.error("Please select at least one case.")
        else:
            # We run one command per case or loop? 
            # pipeline.py accepts --case single arg. So we loop.
            st.warning("Running batch command sequentially...")
            for case in target_case:
                 cmd_to_run.append([python_executable, "pipeline.py", "--config", "config.yaml", "--cmd", step, "--case", case])

elif mode == "2. Annotator Previews":
    # python pipeline.py --config config.yaml --cmd previews --case case1
    target_case = st.multiselect("Select Case(s)", all_cases, default=[all_cases[0]] if all_cases else [])
    
    if st.button("Generate Previews", type="primary"):
        if not target_case:
            st.error("Please select at least one case.")
        else:
             for case in target_case:
                 cmd_to_run.append([python_executable, "pipeline.py", "--config", "config.yaml", "--cmd", "previews", "--case", case])

elif mode == "3. Preprocessing":
    # maskcrop, binmask, resize, tags, split, stats
    action = st.selectbox("Action", ["maskcrop", "binmask", "resize", "tags", "split", "stats", "preview_augs"])
    
    needs_case = action in ["maskcrop", "binmask", "resize", "preview_augs"]
    
    if needs_case:
         target_case = st.multiselect("Select Case(s)", all_cases, default=[all_cases[0]] if all_cases else [])
    else:
         target_case = []
         st.write("This command runs globally or generates global metadata.")

    if st.button(f"Run {action}", type="primary"):
        if needs_case:
             if not target_case:
                st.error("Please select at least one case.")
             else:
                for case in target_case:
                    cmd_to_run.append([python_executable, "pipeline.py", "--config", "config.yaml", "--cmd", action, "--case", case])
        else:
            cmd_to_run = [[python_executable, "pipeline.py", "--config", "config.yaml", "--cmd", action]]

elif mode == "4. Training":
    # python pipeline.py --config config.yaml --cmd train
    st.write("This initiates the training loop using settings from Config.")
    if st.button("Start Training", type="primary"):
        cmd_to_run = [[python_executable, "pipeline.py", "--config", "config.yaml", "--cmd", "train"]]

elif mode == "5. Evaluation":
    # python pipeline.py --config config.yaml --cmd eval --ckpt ...
    st.write("Evaluate a checkpoint on the Test split.")
    
    # Try to find checkpoints
    ckpt_path = st.text_input("Checkpoint Path (relative to project root)", "work_dir/run1_.../training/.../best.pt")
    
    if st.button("Run Evaluation", type="primary"):
        cmd_to_run = [[python_executable, "pipeline.py", "--config", "config.yaml", "--cmd", "eval", "--ckpt", ckpt_path]]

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
