def read_text(path, errors="strict", newline=None):
    last_error = None
    for encoding in ("utf-8-sig", "gb18030", "gbk"):
        try:
            with open(path, "r", encoding=encoding, errors="strict", newline=newline) as file:
                return file.read()
        except UnicodeDecodeError as error:
            last_error = error
    if errors != "strict":
        with open(path, "r", encoding="utf-8-sig", errors=errors, newline=newline) as file:
            return file.read()
    raise last_error
