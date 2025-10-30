# Workshop Slides

MARP presentation for the LangGraph + Redis workshop.

## Viewing the Slides

### Option 1: VS Code with MARP Extension

1. Install [Marp for VS Code](https://marketplace.visualstudio.com/items?itemName=marp-team.marp-vscode)
2. Open `presentation.md` in VS Code
3. Click the preview icon or press `Ctrl+K V`

### Option 2: Export to HTML/PDF

```bash
# Install MARP CLI (requires Node.js)
npm install -g @marp-team/marp-cli

# Export to HTML
marp presentation.md -o export/presentation.html

# Export to PDF
marp presentation.md --pdf -o export/presentation.pdf

# Export with custom theme
marp presentation.md --theme custom-theme.css -o export/presentation.html
```

### Option 3: Online MARP Editor

Visit [Marp Online Editor](https://web.marp.app/) and paste the content of `presentation.md`.

## Slide Structure

The presentation follows this 60-minute timeline:

| Slides | Time | Section |
|--------|------|---------|
| 1-5 | 0-5 min | Introduction & Setup |
| 6-13 | 5-15 min | Memory Architecture Theory |
| 14 | 15-30 min | Exercise 1 (Notebook) |
| 15-20 | 30-40 min | Memory Types Deep Dive |
| 21-26 | 40-50 min | Caching & Exercise 2 |
| 27-28 | 50-58 min | Optimization & Exercise 3 |
| 29-33 | 58-60 min | Wrap-up & Resources |

## Customization

### Theme

The default theme is clean and professional. To customize:

1. Create `custom-theme.css` in this directory
2. Modify colors, fonts, or layouts
3. Export with `--theme custom-theme.css`

### Content

To modify slides:
- Edit `presentation.md` directly
- Slides are separated by `---`
- Use `<!-- _class: lead -->` for title slides
- Add code blocks with triple backticks

## Tips for Presenting

1. **Practice timing**: Each slide ~2 minutes
2. **Live coding**: Switch to notebooks for exercises
3. **Q&A**: Leave buffer time in each section
4. **Backup plan**: Export HTML/PDF as backup
5. **Screen sharing**: Use presentation mode for clean view

## Exporting Tips

**For high-quality exports:**

```bash
# High-res PDF (300 DPI)
marp presentation.md --pdf --allow-local-files -o export/presentation-high.pdf

# With speaker notes
marp presentation.md --html --notes -o export/presentation-notes.html

# Watch mode (auto-refresh during development)
marp presentation.md --watch
```

## Keyboard Shortcuts (VS Code MARP)

- `Ctrl+K V`: Open preview
- `Ctrl+Shift+V`: Toggle preview
- `F5`: Start presentation mode
- Arrow keys: Navigate slides in preview

## Resources

- [MARP Documentation](https://marpit.marp.app/)
- [MARP CLI](https://github.com/marp-team/marp-cli)
- [VS Code Extension](https://marketplace.visualstudio.com/items?itemName=marp-team.marp-vscode)
- [Theme Gallery](https://github.com/marp-team/marp-core/tree/main/themes)
