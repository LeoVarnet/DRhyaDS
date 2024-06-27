import venv
import os
import sys
import platform
import subprocess
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--second-pass", action="store_true")
parser.add_argument('env')
args = parser.parse_args()

scriptPath = os.path.abspath(__file__)
envPath = os.path.join(os.path.dirname(scriptPath), args.env)

if platform.system() == "Darwin" or platform.system() == "Linux":
    newPythonExec = os.path.join(envPath, 'bin', 'python')
elif platform.system() == "Windows":
    newPythonExec = os.path.join(envPath, 'Scripts', 'python.exe')

if not args.second_pass:
    if sys.prefix == sys.base_prefix:
        print("* creating venv")
        envBuilder = venv.EnvBuilder(with_pip=True)
        envBuilder.create(envPath)

        print("* activating venv")
        if platform.system() == "Darwin" or platform.system() == "Linux":
            os.system(f"source \"{envPath}\"/bin/activate")
        elif platform.system() == "Windows":
            os.system(f"\"{envPath}\"\\Scripts\\activate")

        newArgv = [newPythonExec]
        newArgv.extend(sys.argv)
        newArgv.append("--second-pass")
        os.execv(newPythonExec, newArgv)
    else:
        print("* already running in a venv. Exiting to make sure we don't mess an existing env. Type 'deactivate' and re-run this script")
        exit()
else:
    print("* running in the venv")
    print("* setting up dependencies")

    subprocess.check_call([newPythonExec, "-m", "pip", "install", "-r", "requirements.txt"])
