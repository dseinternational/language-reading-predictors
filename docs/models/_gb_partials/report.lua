-- SPDX-License-Identifier: AGPL-3.0-or-later

-- The dev preset skips SHAP, dependence and correlation figures. Also name
-- any missing local plot when rendering an incomplete or archived fit.
function Image(image)
  if image.src:match("^[%w_-]+%.png$") then
    local file = io.open(image.src, "rb")
    if file then
      file:close()
    else
      return pandoc.Emph({pandoc.Str("Figure unavailable in this fit: "), pandoc.Code(image.src)})
    end
  end
end

-- Standalone Quarto renders leave links to sibling report sources unchanged.
function Link(link)
  local report, suffix = link.target:match("^(%.%./lrp%-rli%-gb[gl]%-%d%d%d/index)%.qmd(.*)$")
  if report and (suffix == "" or suffix:match("^[#?]")) then
    link.target = report .. ".html" .. suffix
    return link
  end
end
