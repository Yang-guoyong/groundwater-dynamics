-- tag2docx.lua
-- 仅用于 docx 输出，将 \tag{XXX} 改写为公式显示编号。

function Math(el)
  if el.mathtype == "DisplayMath" and el.text:find("\\tag") then
    local num = el.text:match("\\tag%s*{([^}]*)}")
    if num then
      el.text = el.text:gsub("\\tag%s*{[^}]*}", "")
      el.text = el.text:gsub("%s+$", "")
      el.text = el.text .. "\\qquad\\text{(" .. num .. ")}"
      return el
    end
  end
  return nil
end
