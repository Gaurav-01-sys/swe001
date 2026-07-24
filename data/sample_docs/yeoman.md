# Yeoman – Scaffolding for modern web apps

Yeoman is a set of tools for automating development workflow. The main CLI is `yo`.

## Install
```bash
npm install -g yo
# then install a generator, e.g.
npm install -g generator-webapp
npm install -g generator-node
npm install -g generator-react-webpack
```

## Basic usage
```bash
# List installed generators
yo

# Run a generator
yo webapp
yo node
yo react-webpack

# Run a sub-generator (if the generator provides one)
yo webapp:route
```

## Common generators
- `generator-webapp` – modern frontend web app
- `generator-node` – Node.js module / app
- `generator-express` – Express app
- `generator-angular` / `generator-react` – framework starters

Search more: https://yeoman.io/generators/

## When an agent should use Yeoman
- Scaffolding a brand-new project or feature with best-practice structure
- Adding a new route / component / module that a generator supports
- Avoid hand-writing large amounts of boilerplate when a good generator exists

## Typical agent workflow with Yeoman
1. Check if `yo` is available: `yo --version`
2. See installed generators: `yo`
3. Install a generator if needed: `npm install -g generator-XYZ`
4. Run it non-interactively when possible (many generators accept flags or can be driven with defaults)
5. After scaffolding, run `npm install` / `npm test` and continue normal fix/implement cycle

## Notes for coding agents
- Prefer existing generators over writing hundreds of lines of boilerplate by hand
- After `yo …`, always inspect the generated files (`ls`, `cat`, `git status`) before editing
- Generators often create `package.json`, build configs, and folder structure – treat that as the source of truth
