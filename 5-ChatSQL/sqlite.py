import sqlite3
 
## Connect to sqlite
connection=sqlite3.connect("student.db")
 
## create a curser object to insert record,create table
cursor=connection.cursor()

# create the table
table_info="""
CREATE TABLE IF NOT EXISTS STUDENT(NAME VARCHAR(25),CLASS VARCHAR(25),SECTION VARCHAR(25),MARKS INT)
"""


cursor.execute(table_info)

# insert some more records
cursor.execute("""Insert Into STUDENT values('Koushik','AI','A','90')""")

cursor.execute("""Insert Into STUDENT values('Jhon','AI','A','100')""")

cursor.execute("""Insert Into STUDENT values('Mukesh','AI','A','50')""")

cursor.execute("""Insert Into STUDENT values('jacob','ML','A','90')""")

cursor.execute("""Insert Into STUDENT values('dipesh','ML','A','35')""")

## display all the records 
print("The inserted records are")
data = cursor.execute('''select * from STUDENT''')

for row in data:
    print(row)
    
## Commit the changes in your database



connection.close()