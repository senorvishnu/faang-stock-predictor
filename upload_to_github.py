#!/usr/bin/env python3
"""
Helper script to upload the FAANG project to GitHub.
This script will guide you through the process step by step.
"""

import os
import subprocess
import sys

def run_command(command, description):
    """Run a command and handle errors."""
    print(f"\n🔄 {description}")
    print(f"Running: {command}")
    
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed")
        print(f"Error: {e.stderr}")
        return False

def check_git_installed():
    """Check if git is installed."""
    try:
        subprocess.run(["git", "--version"], check=True, capture_output=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False

def main():
    print("🚀 FAANG Stock Predictor - GitHub Upload Helper")
    print("=" * 50)
    
    # Check if git is installed
    if not check_git_installed():
        print("❌ Git is not installed. Please install Git first:")
        print("   Windows: https://git-scm.com/download/win")
        print("   macOS: brew install git")
        print("   Linux: sudo apt-get install git")
        return
    
    print("✅ Git is installed")
    
    # Check if we're in the right directory
    if not os.path.exists("Faang.csv"):
        print("❌ Faang.csv not found in current directory")
        print("   Please run this script from the project root directory")
        return
    
    print("✅ Faang.csv found")
    
    # Step 1: Initialize git repository
    if not run_command("git init", "Initializing git repository"):
        return
    
    # Step 2: Add all files
    if not run_command("git add .", "Adding all files to git"):
        return
    
    # Step 3: Initial commit
    if not run_command('git commit -m "Initial commit: FAANG Stock Predictor"', "Creating initial commit"):
        return
    
    print("\n🎉 Local git repository created successfully!")
    print("\n📋 Next steps:")
    print("1. Go to https://github.com and create a new repository")
    print("2. Copy the repository URL (e.g., https://github.com/yourusername/faang-stock-predictor.git)")
    print("3. Run the following commands:")
    print("   git remote add origin YOUR_REPOSITORY_URL")
    print("   git branch -M main")
    print("   git push -u origin main")
    
    # Ask if user wants to continue
    response = input("\n❓ Do you have your GitHub repository URL ready? (y/n): ")
    if response.lower() == 'y':
        repo_url = input("Enter your GitHub repository URL: ").strip()
        
        if repo_url:
            if not run_command(f"git remote add origin {repo_url}", "Adding remote repository"):
                return
            
            if not run_command("git branch -M main", "Setting main branch"):
                return
            
            if not run_command("git push -u origin main", "Pushing to GitHub"):
                return
            
            print("\n🎉 Successfully uploaded to GitHub!")
            print(f"📱 Your repository is now available at: {repo_url}")
        else:
            print("❌ No repository URL provided")
    else:
        print("\n📝 Manual steps:")
        print("1. Create repository on GitHub")
        print("2. Run: git remote add origin YOUR_REPOSITORY_URL")
        print("3. Run: git branch -M main")
        print("4. Run: git push -u origin main")

if __name__ == "__main__":
    main()
