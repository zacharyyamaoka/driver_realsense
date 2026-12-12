{#- towncrier's template for one CHANGELOG.md section (versioning/1). WHY our own, not towncrier's markdown default:
    the default appends each fragment's file name as an issue reference ("(rename-port)") and lists `trivial`
    fragments; ours shows the text only and leaves out every type with showcontent = false. WHY the .md name:
    towncrier picks markdown mode (no "=====" under the title) by the template's extension. -#}
{%- for section, _ in sections.items() %}
{%- for category, val in definitions.items() if category in sections[section] and val.showcontent %}

### {{ val.name }}

{% for text, values in sections[section][category].items() -%}
- {{ text }}
{% endfor -%}
{%- endfor %}
{%- endfor %}
{#- a blank line before the previous release's heading #}
{{ "\n" }}