import os
import subprocess
import sys

def main():
    print("Starting Lithophane Generator...")
    app_path = os.path.join(os.path.dirname(__file__), "app.py")
    
    # Check if streamlit is installed
    try:
        import streamlit
    except ImportError:
        print("Streamlit not found. Installing requirements...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
    
    cmd = [
        sys.executable, "-m", "streamlit", "run", app_path,
        "--browser.gatherUsageStats", "false",
        "--server.headless", "false"
    ]
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd)

if __name__ == "__main__":
    main()
