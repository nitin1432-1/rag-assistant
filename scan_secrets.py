import os

def find_api_keys():
    print("🔍 Scanning for hidden API keys...")
    found = False
    
    # Walk through all files in the current directory
    for root, dirs, files in os.walk("."):
        # Skip the .git folder and the .env file (those are allowed)
        if ".git" in root or "__pycache__" in root:
            continue
            
        for file in files:
            if file == ".env" or file == "scan_secrets.py" or file == "poetry.lock":
                continue
                
            file_path = os.path.join(root, file)
            
            try:
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                    # Check for the specific OpenAI key pattern
                    if "sk-" in content and "openai" in content.lower() or "sk-proj" in content:
                        print(f"\n🚨 FOUND KEY IN: {file_path}")
                        print("   -> You must delete the key from this file!")
                        found = True
                    elif "sk-" in content and len(content) < 10000: # Check mostly text files
                         # Broader check for any 'sk-' string that looks like a key
                         import re
                         if re.search(r"sk-[a-zA-Z0-9]{20,}", content):
                             print(f"\n🚨 FOUND KEY IN: {file_path}")
                             print("   -> You must delete the key from this file!")
                             found = True
                             
            except Exception as e:
                pass # Skip files we can't read

    if not found:
        print("\n✅ No keys found in code files. Check your .gitignore!")
    else:
        print("\n❌ Please fix the files listed above and try pushing again.")

if __name__ == "__main__":
    find_api_keys()