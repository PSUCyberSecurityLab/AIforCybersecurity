#!/usr/bin/python3
import argparse
import csv
import os


def main():
    parser = argparse.ArgumentParser(description='UNSW-NB15 data splitter')
    parser.add_argument('files', help='input csv filename', nargs='+')
    parser.add_argument('-d', '--dir', help='destination directory', default='data')
    parser.add_argument('--head', help='head only first N lines, -1 means all of them', type=int, default=-1)
    args = parser.parse_args()

    # keep each output file open for the whole run instead of reopening it per row
    handles = {}

    def write(dirname, filename, linestr):
        path = os.path.join(dirname, filename)
        fout = handles.get(path)
        if fout is None:
            os.makedirs(dirname, exist_ok=True)
            fout = handles[path] = open(path, 'at', encoding='utf-8')
        fout.write(linestr)

    try:
        for f in args.files:
            with open(f, 'rt', encoding='utf-8-sig') as fin:
                csvfin = csv.reader(fin, delimiter=',')
                for lc, line in enumerate(csvfin):
                    if lc == args.head:
                        print("> Extract ", args.head, " lines in file ", f)
                        break
                    srcip = line[0]
                    dstip = line[2]
                    srcdirname = os.path.join(args.dir, srcip)
                    dstdirname = os.path.join(args.dir, dstip)
                    linestr = ','.join(line) + '\n'
                    write(srcdirname, 'flow_from_this.csv', linestr)
                    write(srcdirname, 'flows.csv', linestr)
                    write(dstdirname, 'flow_to_this.csv', linestr)
                    if srcip == dstip:
                        continue
                    write(dstdirname, 'flows.csv', linestr)
            print("> File ", f, " has been extracted successfully.")
    finally:
        for fout in handles.values():
            fout.close()


if __name__ == '__main__':
    print("=====SPLIT UNSW-NB15 BEGINS=====")
    main()
    print("=====SPLIT UNSW-NB15 ENDS=====")
