_**task1:**_ Write a program, which reads weights (lbs.) of N students into a list and convert these weights to kilograms in a separate<br><br>
_**task2**_:Write a program that returns every other char of a given string starting with first using a function named “string_alternative”<br><br>
_**task3:**_  Write a python program to find the wordcount in a file for each line and then print the output. Finally store the output back to the file.<br><br>
_## Task1:_
## Write a program, which reads weights (lbs.) of N students into a list and convert these weights to kilograms in a separate list using:
1) Loops and<BR>
2) List comprehensions <BR>
N: No of students (Read input from user)<BR>
  ###  Ex: 	<BR>
     L1: [150,155, 145, 148]
     Output: [68.03, 70.3, 65.77, 67.13]

*using input() method to get a number of students.
*for loop to get weight in LBs for each student in the given range .
* each weight is multiplied by the unit 0.453592 and appended to a weight list.

``# create two lists`
`# list of weight in LBs`
`w_LB = []`
`# list of weight in KGs`
`w_KG = []`

`# enter the number of students`
`num_stu = int(input("How many students do you have : "))`
`for st in range(num_stu):`
    `w = float(input("Enter the weight of student %s in LBS please : " %st))`
`# add the weight to the weight list in lbs`
    `w_LB.append(w)`
    `w = w * 0.453592`

`# round the weight for only two and add it to the weight list kg`
    `w_KG.append(round(w, 2))`

`# print the students weight list in lbs`
`print("this is the list of students weight in lbs")`
`print(w_LB)`

`# print the students weight list in kilograms`
`print("this is the list of students weight in kilograms")`
`print(w_KG)``
***
_## Task2:_

## Write a program that returns every other char of a given string starting with first using a function named “string_alternative”
    Str = “Good evening”`
    Output: Go vnn`


Note: You need to create a function named “string_alternative” for this program and call it from main function.
***

_## Task3:_

## Write a python program to find the wordcount in a file for each line and then print the output. Finally store the output back to the file.
       Input: a file includes two line
       Python Course
       Deep Learning Course 
       Output:
       Python: 1
       Course: 2
       Deep: 1
       Learning: 1
Note: Your program should work for any number of lines. 


