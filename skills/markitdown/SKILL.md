---
name: markitdown
description: Read PDF, Word, PowerPoint, Excel and other office documents by converting them to Markdown with markitdown first.
applies_to: ["*.pdf", "*.docx", "*.doc", "*.pptx", "*.ppt", "*.xlsx", "*.xls", "*.odt", "*.epub", "*.msg"]
keywords: [pdf, docx, word document, powerpoint, pptx, spreadsheet, xlsx]
roles: [developer]
---
# Reading documents with markitdown

PDF, Word, PowerPoint, Excel and similar files are binary. **Never read them with `read_file`** (you get noise,
not text) and never paste their raw contents anywhere. Convert them to Markdown first and work from that.

1. Convert the document to a scratch file **outside the repository**, so it is never committed:

   ```
   mkdir -p /tmp/markitdown && markitdown "docs/spec.pdf" -o /tmp/markitdown/spec.md
   ```

   (`python -m markitdown` works too.) Quote paths that contain spaces.

2. Read the Markdown in parts, for example:

   ```
   wc -l /tmp/markitdown/spec.md
   sed -n '1,200p' /tmp/markitdown/spec.md
   grep -n -i "keyword" /tmp/markitdown/spec.md
   ```

3. Cite what you used by the document's path and section, not by the scratch file.

If `markitdown` isn't installed (`command not found`), don't install it and don't try other converters: say in
your summary that the document couldn't be read, so a person can add `markitdown` to the agent's image.
