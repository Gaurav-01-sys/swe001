# Python Basics for Software Engineering Agents

## File Operations
To read a file in Python:
```python
with open("filename.txt", "r") as f:
    content = f.read()
```

To write a file:
```python
with open("filename.txt", "w") as f:
    f.write("Hello World")
```

## Subprocess for Shell Commands
```python
import subprocess
result = subprocess.run(["ls", "-la"], capture_output=True, text=True)
print(result.stdout)
```

## Common Debugging Patterns
- Use print statements or logging
- Check exit codes from commands
- Always handle exceptions when reading files

## Git Commands for Agents
- git status
- git diff
- git add .
- git commit -m "message"
- git checkout -b feature-branch
