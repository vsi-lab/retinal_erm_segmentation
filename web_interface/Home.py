import streamlit as st
import os
import yaml
import subprocess
import sys
import time

st.set_page_config(
    page_title="Retinal Segmentation Pipeline",
    page_icon="👁️",
    layout="wide"
)

st.title("👁️ Retinal Segmentation Pipeline")

# Helper to read config
def load_config():
    if os.path.exists("config.yaml"):
        with open("config.yaml", "r") as f:
            return yaml.safe_load(f)
    return None

config = load_config()

st.markdown("""
Welcome to the **Retinal Segmentation Pipeline** interface. 
Use the sidebar to navigate between different modules.
""")

col1, col2, col3 = st.columns(3)

with col1:
    st.info("### 1. Configuration")
    st.write("Edit project settings, paths, and hyperparameters.")
    st.page_link("pages/1_Configuration.py", label="Go to Config", icon="⚙️")

with col2:
    st.info("### 2. Run Pipeline")
    st.write("Execute data preparation, training, and evaluation steps.")
    st.page_link("pages/2_Run_Pipeline.py", label="Go to Runner", icon="🚀")

with col3:
    st.info("### 3. Gallery")
    st.write("Inspect datasets, masks, and training results.")
    st.page_link("pages/3_Gallery.py", label="Go to Gallery", icon="🖼️")

st.divider()

st.subheader("Quick Start")
col_qs1, col_qs2 = st.columns([1, 3])
with col_qs1:
    if st.button("📂 Organize Dataset", type="primary", help="Run tools/organize_dataset.py"):
        try:
            with st.status("Running Organization Script...", expanded=True) as status:
                st.write("Executing `tools/organize_dataset.py`...")
                process = subprocess.Popen(
                    [sys.executable, "tools/organize_dataset.py"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    cwd=os.getcwd()
                )
                
                log_area = st.empty()
                full_log = ""
                for line in iter(process.stdout.readline, ''):
                    full_log += line
                    log_area.code(full_log[-1000:], language="text")
                
                process.stdout.close()
                return_code = process.wait()
                
                if return_code == 0:
                    status.update(label="Organization Complete!", state="complete", expanded=False)
                    st.success("Dataset organized successfully!")
                    time.sleep(1)
                    st.rerun()
                else:
                    status.update(label="Failed!", state="error", expanded=True)
                    st.error(f"Failed with exit code {return_code}")
        except Exception as e:
            st.error(f"Error: {e}")

with col_qs2:
    st.info("ℹ️ **First time?** Click this button to organize your `ImageSegmentation` data into the `work_dir` structure.")

st.divider()

st.subheader("Project Status")

if config:
    st.success("✅ `config.yaml` found and loaded.")
    
    col_a, col_b = st.columns(2)
    with col_a:
        st.write("**Active Run ID:**")
        st.code(config.get('run_id', 'N/A'))
        
        st.write("**Data Root:**")
        st.code(config.get('data_root', 'N/A'))

    with col_b:
        cases = config.get('cases', [])
        st.write(f"**Defined Cases ({len(cases)}):**")
        case_ids = [c.get('case_id') for c in cases]
        st.write(", ".join(case_ids))
        
        st.write("**Model:**")
        st.code(config.get('train', {}).get('model', 'N/A'))

else:
    st.error("❌ `config.yaml` not found in project root.")
    st.warning("Please ensure you are running this app from the project root directory.")

st.sidebar.success("Select a page above.")
