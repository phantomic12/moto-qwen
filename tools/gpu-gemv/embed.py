import sys
bs = chr(92)
src = open(sys.argv[1], "r", newline="").read()
out = ["/* generated from %s */\n" % sys.argv[1], "static const char *KERNEL_SRC =\n"]
for line in src.splitlines(keepends=True):
    esc = line.replace(bs, bs + bs).replace('"', bs + '"').replace("\n", bs + "n").replace("\r", bs + "r")
    out.append('    "' + esc + '"\n')
out.append(";\n")
open(sys.argv[2], "w", newline="").write("".join(out))
