"""
Make the pages of the GitHub wiki from the descriptions and signatures in src/, and the examples in docs/examples/.

Usage: python tools/make_wiki.py OUTPUT_FOLDER

The code is only read, not imported, so wsi_data does not need to be installed.
"""
import ast
import html
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
GITHUB = "https://github.com/tsikup/wsi_data/blob/master"
GROUPS = {  # title: (description, modules)
    "Slides and tiles": (
        "Read parts of a slide at any magnification, and plan where a tile is read.",
        ["wholeslidedata.wholeslideimage", "wholeslidedata.files", "wholeslidedata.tile"],
    ),
    "Annotations and sampling": (
        "Find slides and their QuPath annotations, turn outlines into tiles and masks, and draw samples from them.",
        ["wholeslidedata.utils", "wholeslidedata.dataset", "wholeslidedata.samplers", "wholeslidedata.callbacks",
         "wholeslidedata.parser"],
    ),
    "PyTorch datasets": ("Give the tiles of one slide to PyTorch.", ["datasets.wsi_datasets"]),
    "HDF5 files": (
        "Save tiles or features in HDF5 files, and read them back for training.",
        ["datasets.h5_writer", "datasets.h5_datasets"],
    ),
    "Training": (
        "Change tiles at random, and balance the labels.", ["augmentations", "samplers.balanced", "utils"],
    ),
    "Tissue segmentation": (
        "Find the tissue on a slide with your own trained network.",
        ["tissue_segmentation.segmentor", "tissue_segmentation.unet"],
    ),
}
SPECIAL = {  # special methods, as people use them
    "__getitem__": "{0}[{1}]", "__len__": "len({0})", "__call__": "{0}({1})", "__next__": "next({0})",
}
HOME = f"""\
This wiki describes every public class and function of `wsi_data`: what it does, its arguments and what it returns.
To install the package and for a first look, read the [README]({GITHUB}/README.md).

- Every class has its own page, with all its methods. The functions of one module are together on a page.
- A spacing is the size of a pixel in micrometres (µm). Level 0 is the largest image in a slide file. Positions on a
  slide are in pixels of level 0, unless the description says something else.
- The examples that read a slide use `slides/case1.tif`, with a pixel size of 0.25 µm, and its QuPath annotations
  `annotations/case1.geojson`, with the labels `healthy` and `tumor`. The numbers they print depend on your files.
- Run each example in a new folder that has only the files it reads. Many examples write a file such as
  `case1.h5` or a folder `features`, and stop with an error if it exists already.
- If the code gives no type for an argument, the table shows the type of its default value, or nothing.
- The pages describe the newest code. Older versions can differ: see
  [what changed]({GITHUB}/docs/migration.md). To change the code, read [Development]({GITHUB}/docs/development.md).
"""
FOOTER = "Made from the code by `tools/make_wiki.py`; changes made here by hand are overwritten.\n"


def is_public(node):
    return isinstance(node, (ast.ClassDef, ast.FunctionDef)) and not node.name.startswith("_")


def is_decorated(node, name):
    return any(name in ast.unparse(decorator) for decorator in node.decorator_list)


def anchor(heading):
    """The anchor that GitHub makes for a heading."""
    return re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")


def unwrap(text):
    """Join the lines of each paragraph and list item, because some pages of GitHub show line breaks."""
    return re.sub(r"(?<!\n)\n(?!\n| *- ) *", " ", text)


def read_docstring(node):
    """Return the text of a docstring, and its fields as lists [kind, name, text]."""
    text, fields = [], []
    for line in (ast.get_docstring(node) or "").splitlines():
        if field := re.match(r":(\w+) ?([^:]*):\s*(.*)", line):
            fields.append(list(field.groups()))
        elif fields:
            fields[-1][2] += " " + line.strip()
        else:
            text.append(line)
    return "\n".join(text).strip(), fields


def summary(node):
    """The first sentence of a docstring."""
    paragraph = " ".join(read_docstring(node)[0].split("\n\n")[0].split())
    return re.match(r".*?[.](?=\s|$)|.*", paragraph).group()


def read_arguments(function, is_method=True):
    """Return the arguments as (name, type, default), without the self or cls of a method. The last two can be None."""
    given = function.args
    names = [*given.posonlyargs, *given.args]
    defaults = [None] * (len(names) - len(given.defaults)) + given.defaults
    arguments = list(zip(names, defaults))
    if given.vararg or given.kwonlyargs:
        arguments.append((given.vararg or ast.arg(""), None))
        arguments[-1][0].arg = "*" + arguments[-1][0].arg
    arguments += zip(given.kwonlyargs, given.kw_defaults)
    if given.kwarg:
        arguments.append((ast.arg("**" + given.kwarg.arg, given.kwarg.annotation), None))
    if is_method and not is_decorated(function, "staticmethod"):
        arguments = arguments[1:]
    return [(a.arg, a.annotation, default) for a, default in arguments]


def show_type(annotation, default):
    if annotation is not None:
        return annotation.value if isinstance(annotation, ast.Constant) else ast.unparse(annotation)
    value = getattr(default, "value", None)
    if isinstance(default, ast.Tuple):
        return "tuple"
    if isinstance(value, (bool, str)):
        return type(value).__name__
    return "number" if isinstance(value, (int, float)) else ""


def show_signature(name, arguments, returns=None):
    """A call with its arguments, on several lines if it is long."""
    parts = []
    for argument, annotation, default in arguments:
        part = argument if annotation is None else f"{argument}: {ast.unparse(annotation)}"
        if default is not None:
            part += ("=" if annotation is None else " = ") + ast.unparse(default)
        parts.append(part)
    end = ")" if returns is None else f") -> {ast.unparse(returns)}"
    line = f"{name}({', '.join(parts)}{end}"
    if len(line) > 80 and parts:
        line = f"{name}(\n" + "".join(f"    {part},\n" for part in parts) + end
    return f"```python\n{line}\n```"


def table(header, rows):
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(" ".join(cell.split()).replace("|", r"\|") for cell in line) + " |"
                     for line in lines)


class Package:
    """All public classes and functions, and the links to them."""

    def __init__(self, root):
        self.root = root
        self.modules = {path: ast.parse((root / "src/wsi_data" / path).with_suffix(".py").read_text("utf-8"))
                        for _, names in GROUPS.values() for path in (name.replace(".", "/") for name in names)}
        self.classes, self.links, self.modules_of = {}, {}, {}
        for path, tree in self.modules.items():
            for node in filter(is_public, tree.body):
                self.modules_of[node.name] = path
                if isinstance(node, ast.ClassDef):
                    self.classes[node.name] = node
                    self.links[node.name] = node.name
                else:
                    self.links[node.name] = f"{self.function_page(path)}#{anchor(node.name)}"

    @staticmethod
    def function_page(path):
        return "Functions-" + path.replace("/", "-")

    def prose(self, text, own="", links={}):
        """Escape a text for Markdown, except the code in it, and link the names of classes, functions and methods."""
        targets = {**self.links, **links}
        targets.pop(own, None)
        plain_names = re.compile(rf"\b({'|'.join(name for name in self.links if name != own)})\b")
        result = []
        for part in re.split(r"(```.*?```|``.+?``|`.+?`)", text, flags=re.DOTALL):
            name = part.strip("`").removesuffix("()")
            if not part.startswith("`"):
                part = re.sub(r"([*\[\]])", r"\\\1", html.escape(part, quote=False))
                part = plain_names.sub(lambda match: f"[{match[0]}]({self.links[match[0]]})", part)
            if not part.startswith("```"):
                part = unwrap(part)
            if name in targets:
                part = f"[{part}]({targets[name]})"
            result.append(part)
        return "".join(result)

    def bases(self, node):
        """Return the base classes from this package, and the full names of the others."""
        imported = {}
        for line in self.modules[self.modules_of[node.name]].body:
            if isinstance(line, ast.ImportFrom) and not line.level and not line.module.startswith("wsi_data"):
                imported.update({name.asname or name.name: f"{line.module}.{name.name}" for name in line.names})
        own, other = [], []
        for base in map(ast.unparse, node.bases):
            first, dot, rest = base.partition(".")
            if first in imported:
                other.append(imported[first] + dot + rest)
            elif base in self.classes:
                own.append(base)
        return own, other

    def import_line(self, name):
        path = self.modules_of[name]
        package = self.root / "src/wsi_data" / Path(path).parent / "__init__.py"
        if re.search(rf"^__all__ = .*\b{name}\b", package.read_text("utf-8"), re.MULTILINE):
            path = str(Path(path).parent)
        code = f"{GITHUB}/src/wsi_data/{self.modules_of[name]}.py"
        return f"```python\nfrom wsi_data.{path.replace('/', '.')} import {name}\n```\n\n[Code]({code})"

    def example(self, name):
        path = self.root / f"docs/examples/{name}.py"
        return [f"**Example**\n\n```python\n{path.read_text('utf-8').strip()}\n```"] if path.exists() else []

    def fields(self, arguments, fields, prose, title="Argument"):
        """The table of the arguments, then what is returned and raised."""
        described = {name: text for kind, name, text in fields if kind in ("param", "ivar")}
        rows = []
        for name, annotation, default in arguments:
            if name != "*":
                kind = show_type(annotation, default)
                rows.append([f"`{name}`", f"`{kind}`" if kind else "",
                             "required" if default is None and not name.startswith("*") else
                             f"`{ast.unparse(default)}`" if default else "", prose(described.get(name.strip("*"), ""))])
        blocks = [table([title, "Type", "Default", "Description"], rows)] if rows else []
        blocks += [f"**Returns:** {prose(text)}" for kind, _, text in fields if kind == "return"]
        raised = [f"- `{name}`: {prose(text)}" for kind, name, text in fields if kind == "raises"]
        return blocks + (["**Raises:**\n\n" + "\n".join(raised)] if raised else [])

    def method_heading(self, owner, method):
        """The name of a method, or for a special method how it is used, such as `dataset[i]`."""
        if method.name not in SPECIAL:
            return method.name
        thing = next((word for word in ("sampler", "callback") if word in owner.lower()), "dataset")
        return SPECIAL[method.name].format(thing, ", ".join(name for name, *_ in read_arguments(method)))

    def methods(self, name):
        """The public and special methods in a class, without the setters, and the public names that it assigns."""
        body = self.classes[name].body
        methods = [node for node in body if isinstance(node, ast.FunctionDef)
                   and (is_public(node) or node.name in SPECIAL) and not is_decorated(node, ".setter")]
        assigned = {target.id: ast.unparse(node.value) for node in body if isinstance(node, ast.Assign)
                    for target in node.targets if not target.id.startswith("_")}
        return methods, assigned

    def inherited(self, name):
        """The methods that a class has from its bases in this package, as (base, method)."""
        methods, assigned = self.methods(name)
        known = {method.name for method in methods} | set(assigned)
        found = []
        for base in self.bases(self.classes[name])[0]:
            for owner, method in [*((base, method) for method in self.methods(base)[0]), *self.inherited(base)]:
                if method.name not in known:
                    known.add(method.name)
                    found.append((owner, method))
        return found

    def constructor(self, name, prose):
        node = self.classes[name]
        fields = read_docstring(node)[1]
        if is_decorated(node, "dataclass"):
            values = [(line.target.id, line.annotation, line.value) for line in node.body
                      if isinstance(line, ast.AnnAssign)]
            return [show_signature(name, values), *self.fields(values, fields, prose, title="Field")]
        owner = name
        while True:
            init = next((n for n in self.classes[owner].body if getattr(n, "name", "") == "__init__"), None)
            own, other = self.bases(self.classes[owner])
            if init or not own:
                break
            owner = own[0]
        if init is None:
            # The defaults are in the other package, so they are in the descriptions and not in the table.
            rows = [[f"`{argument}`", prose(text)] for kind, argument, text in fields if kind == "param"]
            return [f"The constructor comes from `{other[0]}`, which is not part of this package.",
                    f"```python\n{name}({', '.join(f'{argument}=...' for _, argument, _ in fields)})\n```",
                    table(["Argument", "Description"], rows)]
        arguments = read_arguments(init)
        text, init_fields = read_docstring(init)
        note = [] if owner == name else [f"The arguments are those of [{owner}]({owner}#constructor)."]
        blocks = [*note, show_signature(name, arguments), prose(text)]
        return blocks + self.fields(arguments, init_fields + fields, prose)

    def class_page(self, name):
        node = self.classes[name]
        methods, assigned = self.methods(name)
        headings = {method.name: self.method_heading(name, method) for method in methods}
        links = {method.name: f"#{anchor(headings[method.name])}" for method in methods
                 if not is_decorated(method, "property")}

        def prose(text):
            return self.prose(text, name, links)

        own, other = self.bases(node)
        bases = [f"[{base}]({base})" for base in own] + [f"`{base}`" for base in other]
        blocks = [self.import_line(name), "Based on " + ", ".join(bases) + "." if bases else "",
                  prose(read_docstring(node)[0]), *self.example(name), "## Constructor",
                  *self.constructor(name, prose)]
        rows = [[f"[`{headings[method.name]}`](#{anchor(headings[method.name])})", prose(summary(method))]
                for method in methods]
        rows += [[f"`{method}`", f"The same as `{source}` of another package. See the description of the class."]
                 for method, source in assigned.items()]
        for owner, method in self.inherited(name):
            heading = self.method_heading(owner, method)
            rows.append([f"[`{heading}`]({owner}#{anchor(heading)})",
                         f"{prose(summary(method))} From [{owner}]({owner})."])
        if rows:
            blocks += ["## Methods and properties", table(["Name", "Description"], rows)]
        for method in methods:
            blocks += [f"### `{headings[method.name]}`", *self.method(node, method, prose)]
        return blocks

    def method(self, owner, method, prose):
        text, fields = read_docstring(method)
        arguments = read_arguments(method)
        if is_decorated(method, "property"):
            kind = f"Property, `{ast.unparse(method.returns)}`." if method.returns else "Property."
            blocks = [kind, prose(text)]
            for setter in owner.body:
                if getattr(setter, "name", "") == method.name and is_decorated(setter, ".setter"):
                    setter_text, setter_fields = read_docstring(setter)
                    rest = setter_text.removeprefix(summary(setter))
                    blocks += [prose(f"It can be changed with `=`.{rest}"),
                               *self.fields(read_arguments(setter), setter_fields, prose)]
            return blocks
        blocks = []
        if is_decorated(method, "staticmethod"):
            blocks = [show_signature(f"{owner.name}.{method.name}", arguments, method.returns), "Static method."]
        elif is_decorated(method, "classmethod"):
            blocks = [show_signature(f"{owner.name}.{method.name}", arguments, method.returns), "Class method."]
        elif method.name not in SPECIAL:
            blocks = [show_signature(method.name, arguments, method.returns)]
        return [*blocks, prose(text), *self.fields(arguments, fields, prose)]

    def pages(self):
        """Return the text of every page, by file name."""
        pages, home, sidebar = {}, [unwrap(HOME)], ["**[Home](Home)**"]
        for group, (description, modules) in GROUPS.items():
            rows, menu, intros = [], [], []
            for path in (module.replace(".", "/") for module in modules):
                functions = [f"Functions of `wsi_data.{path.replace('/', '.')}`.",
                             self.prose(ast.get_docstring(self.modules[path]) or "")]
                intro = (ast.get_docstring(self.modules[path]) or "").split("\n\n")[0]
                intros.append(f"- `wsi_data.{path.replace('/', '.')}`: {self.prose(intro)}")
                public = list(filter(is_public, self.modules[path].body))
                for node in public:
                    name = node.name
                    link = f"[`{name}`]({self.links[name]})"
                    rows.append([link, self.prose(summary(node), name)])
                    menu.append(f"- {link}")
                    if name in self.classes:
                        pages[f"{name}.md"] = self.class_page(name)
                    else:
                        text, fields = read_docstring(node)
                        arguments = read_arguments(node, is_method=False)

                        def prose(text, own=name):
                            return self.prose(text, own)

                        functions += [f"## `{name}`", self.import_line(name),
                                      show_signature(name, arguments, node.returns), prose(text),
                                      *self.fields(arguments, fields, prose), *self.example(name)]
                if any(node.name not in self.classes for node in public):
                    pages[f"{self.function_page(path)}.md"] = functions
            home += [f"## {group}", description, "\n".join(intros), table(["Name", "Description"], rows)]
            sidebar += [f"**{group}**", "\n".join(menu)]
        pages.update({"Home.md": home, "_Sidebar.md": sidebar, "_Footer.md": [FOOTER]})
        return {name: "\n\n".join(block.strip() for block in blocks if block) + "\n" for name, blocks in pages.items()}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    for file, page in Package(ROOT).pages().items():
        (folder / file).write_text(page, encoding="utf-8")
