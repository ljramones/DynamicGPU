#!/usr/bin/env python3
"""Reject production Java selectors that compare GPU adapter names. Diagnostic reads are allowed."""
import re
import sys
from pathlib import Path

# Keep offsets and statement boundaries, but discard comments and the contents of literals.
NON_CODE = re.compile(r'//[^\n]*|/\*.*?\*/|""".*?"""|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', re.S)
IDENT = r'[A-Za-z_$][\w$]*'
COMPARISON = re.compile(r'==|!=|\b(?:equals(?:IgnoreCase)?|compareTo(?:IgnoreCase)?|contains|matches|'
                        r'startsWith|endsWith|indexOf|lastIndexOf|getOrDefault|switch)\s*\(')


def violations(source):
    def mask(match):
        token = match.group()
        return ''.join('\n' if ch == '\n' else ' ' for ch in token) if token.startswith('/') else '""' + '\n' * token.count('\n')
    clean = NON_CODE.sub(mask, source)
    adapters = {'adapter'}
    adapters.update(re.findall(r'\bGpuAdapter\s+(' + IDENT + r')', clean))
    adapters.update(re.findall(r'\b(?:var|GpuAdapter)\s+(' + IDENT + r')\s*=\s*[^;{}]*?\badapters?\s*\(', clean))
    adapters.update(re.findall(r'\badapters\s*\(\s*\)[^;{}]*?\b(?:filter|map|anyMatch|noneMatch|allMatch)'
                               r'\s*\(\s*(' + IDENT + r')\s*->', clean))
    names = '|'.join(re.escape(a) for a in sorted(adapters))
    access = r'(?:\badapter\s*\(\s*\)|\b(?:' + names + r'))\s*\.\s*name\s*\(\s*\)|\b(?:deviceName(?:String)?|adapterName)\s*\('
    lines = []
    aliases = set()
    for statement in re.finditer(r'[^;{}]+', clean):
        code = statement.group()
        refs = access
        if aliases:
            refs += r'|\b(?:' + '|'.join(re.escape(s) for s in aliases) + r')\b'
        if not re.search(refs, code):
            continue
        # Remember names saved for comparison in a later statement.
        assignment = re.search(r'\b(' + IDENT + r')\s*=(?!=)\s*([^=]*)', code)
        if assignment and re.search(refs, assignment[2]) and not COMPARISON.search(assignment[2]):
            aliases.add(assignment[1])
        # Exclude a preceding conditional when the name is read only in the subsequent log or exception.
        comparison_code = re.split(r'\b(?:throw|System\s*\.\s*(?:out|err)|(?:LOG|LOGGER|logger)\s*\.)', code)[0]
        if re.search(refs, comparison_code) and COMPARISON.search(comparison_code):
            lines.append(clean.count('\n', 0, statement.start() + re.search(refs, comparison_code).start()) + 1)
    return lines


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
    problems = []
    for path in sorted(root.glob('**/src/main/java/**/*.java')):
        if 'target' not in path.relative_to(root).parts and not any(part.startswith('.') for part in path.relative_to(root).parts):
            problems.extend(f'{path}:{line}: use a capability or registered profile for routing'
                            for line in violations(path.read_text()))
    if problems:
        sys.exit('\n'.join(problems))
    print('Production adapter-name routing check passed')


if __name__ == '__main__':
    main()
