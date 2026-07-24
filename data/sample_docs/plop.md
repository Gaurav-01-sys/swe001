# Plop.js – micro-generator framework

Plop is a lightweight alternative to Yeoman focused on **in-project** scaffolding.
It lives inside the repo as a devDependency + a `plopfile.js`.

Official site: https://plopjs.com/
GitHub: https://github.com/plopjs/plop

## Why Plop instead of Yeoman?
- No global generator packages to publish/install
- Generators are just code + Handlebars templates in the same repo
- Easy for a team to keep consistent (components, routes, tests, etc.)
- Much simpler than writing a full Yeoman generator

## Install
```bash
npm install --save-dev plop
# or
pnpm add -D plop
```

Optional convenience script in package.json:
```json
"scripts": {
  "plop": "plop"
}
```

## Minimal plopfile.js
```js
export default function (plop) {
  plop.setGenerator("component", {
    description: "React component",
    prompts: [
      { type: "input", name: "name", message: "Component name?" }
    ],
    actions: [
      {
        type: "add",
        path: "src/components/{{pascalCase name}}/{{pascalCase name}}.tsx",
        templateFile: "plop-templates/Component.tsx.hbs"
      },
      {
        type: "add",
        path: "src/components/{{pascalCase name}}/{{pascalCase name}}.test.tsx",
        templateFile: "plop-templates/Component.test.tsx.hbs"
      }
    ]
  });
}
```

## Run
```bash
npx plop
npx plop component
# non-interactive (useful for agents):
npx plop component -- --name Button
```

## Common helpers (built-in)
- `{{camelCase name}}`
- `{{pascalCase name}}`
- `{{kebabCase name}}`
- `{{snakeCase name}}`

## When an agent should use Plop
1. Repo already has `plopfile.js` → use it (`npx plop` or `npm run plop`)
2. Task requires creating many similar files (components, routes, modules) → create or extend a Plop generator instead of manual copy-paste
3. Prefer Plop over Yeoman for day-to-day in-repo generation; keep Yeoman/Cookiecutter for full project boots

## Typical agent flow
```bash
ls plopfile.js plop-templates 2>/dev/null || echo "no plop yet"
npx plop --help
npx plop component -- --name MyWidget
ls src/components/MyWidget
```
