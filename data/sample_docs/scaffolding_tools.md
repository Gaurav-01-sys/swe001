# Scaffolding tools – Yeoman alternatives

## Quick comparison

| Tool | Best for | Config | Install style | Notes |
|------|----------|--------|---------------|-------|
| **Yeoman** (`yo`) | Full new apps + ecosystem of generators | Generator packages | Global `yo` + `generator-*` | Mature, heavier, great public starters |
| **Plop** | In-project micro-generators (components, routes, modules) | `plopfile.js` in the repo | Local devDependency | Lightweight, team-friendly, Handlebars |
| **Hygen** | Fast consistent file snippets | Template folders (mostly no JS) | Local or global | Very simple, scalable |
| **Cookiecutter** | New projects (esp. Python / polyglot) | Jinja2 templates + `cookiecutter.json` | `pip install cookiecutter` | Cross-language standard |
| **SAO** | New project scaffolding | SAO templates | CLI | Similar space to Yeoman |
| **Slush** | Gulp-based generators | Older | Less active today | Historical alternative |

## When to prefer which

- **Brand-new full application** → Yeoman generator *or* Cookiecutter (Python) *or* official CLIs (`create-react-app`, `npm create vite`, etc.)
- **Repeated in-repo patterns** (new React component, new API route, new module) → **Plop** or **Hygen**
- **Python packages / data projects** → Cookiecutter
- **Minimal setup, templates live in the repo** → Plop / Hygen

## Agent guidance
1. Look for an existing `plopfile.js`, `hygen` templates, or `.cookiecutter` / Yeoman setup in the repo first.
2. Prefer the tool already adopted by the project.
3. If nothing exists and the task is “add many similar files”, suggest adding a small Plop generator rather than copy-pasting.
4. For green-field apps, Yeoman / Cookiecutter / framework CLIs are still fine.
