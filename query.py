"""用 Python 自带的 SQLite 练习查询，无需另装数据库服务。"""
import argparse
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--sql", help="一条 SQL 查询")
    group.add_argument("--file", type=Path, help="保存一条查询的 SQL 文件")
    parser.add_argument("--limit", type=int, default=20, help="最多显示多少行，默认 20")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit 必须至少为 1")
    database = ROOT / "data/processed/retail.sqlite"
    if not database.exists():
        raise SystemExit("数据库尚未生成，请先运行 python run.py。")
    statement = args.sql if args.sql is not None else args.file.read_text(encoding="utf-8")
    connection = sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)
    try:
        cursor = connection.execute(statement)
        if cursor.description:
            print(" | ".join(column[0] for column in cursor.description))
            rows = cursor.fetchmany(args.limit + 1)
            for row in rows[:args.limit]:
                print(" | ".join("NULL" if value is None else str(value) for value in row))
            print(f"显示 {min(len(rows), args.limit)} 行" + ("（还有更多结果）" if len(rows) > args.limit else ""))
    except sqlite3.Error as error:
        raise SystemExit(f"SQL 执行失败：{error}") from error
    finally:
        connection.close()


if __name__ == "__main__":
    main()
