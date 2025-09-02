# System Launcher - Installs dependencies and starts the Gulf Craft deduplication system

import subprocess
import sys
import os

def install_requirements():
    # Install all needed software packages
    print(" Installing required software packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "Required_Software_List.txt"])
        print("✅ All software packages installed successfully!")
    except subprocess.CalledProcessError:
        print("❌ Failed to install requirements. Please run manually:")
        print("pip install -r Required_Software_List.txt")
        return False
    return True

def launch_app():
    # Start the web application
    print(" Starting Gulf Craft AI Deduplication System...")
    print(" The web interface will open in your default browser")
    print(" Press Ctrl+C to stop the system when you're done")
    print("-" * 50)
    
    try:
        # Start the web server with the main application
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            "FrontEnd_StreamLit.py",
            "--server.port", "8501",
            "--server.headless", "false",
            "--browser.gatherUsageStats", "false"
        ])
    except KeyboardInterrupt:
        print("\n System stopped by user")
    except Exception as e:
        print(f"❌ Error starting the system: {e}")

def main():
    # Main function - checks files and starts the system
    print(" Gulf Craft - AI Product Deduplication System")
    print("=" * 60)
    
    # Check if all required files are present
    if not os.path.exists("Required_Software_List.txt"):
        print("❌ Required_Software_List.txt not found!")
        return
    
    if not os.path.exists("FrontEnd_StreamLit.py"):
        print("❌ FrontEnd_StreamLit.py not found!")
        return
    
    # Install software and start the system
    if install_requirements():
        launch_app()

if __name__ == "__main__":
    main()