import csv
from pathlib import Path

DATA_FILE = Path(__file__).with_name("students.csv")


def load_students():
    """Load student records from the CSV file."""
    if not DATA_FILE.exists():
        return []
    with DATA_FILE.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def save_students(students):
    """Save all student records to the CSV file."""
    fields = ["student_id", "name", "age", "course", "marks", "grade"]
    with DATA_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(students)


def calculate_grade(marks):
    """Return a grade based on marks out of 100."""
    if marks >= 90:
        return "A+"
    if marks >= 80:
        return "A"
    if marks >= 70:
        return "B"
    if marks >= 60:
        return "C"
    if marks >= 50:
        return "D"
    return "F"


def get_int(prompt, minimum=None, maximum=None):
    while True:
        try:
            value = int(input(prompt).strip())
            if minimum is not None and value < minimum:
                print(f"Enter a value of at least {minimum}.")
                continue
            if maximum is not None and value > maximum:
                print(f"Enter a value no greater than {maximum}.")
                continue
            return value
        except ValueError:
            print("Please enter a valid whole number.")


def find_student(students, student_id):
    return next((s for s in students if s["student_id"] == student_id), None)


def add_student():
    students = load_students()
    student_id = input("Student ID: ").strip()
    if not student_id:
        print("Student ID cannot be empty.")
        return
    if find_student(students, student_id):
        print("A student with this ID already exists.")
        return

    name = input("Full name: ").strip()
    if not name:
        print("Name cannot be empty.")
        return
    age = get_int("Age: ", 1, 120)
    course = input("Course: ").strip()
    marks = get_int("Marks (0-100): ", 0, 100)

    students.append({
        "student_id": student_id,
        "name": name,
        "age": str(age),
        "course": course,
        "marks": str(marks),
        "grade": calculate_grade(marks),
    })
    save_students(students)
    print("Student added successfully.")


def view_students():
    students = load_students()
    if not students:
        print("No student records found.")
        return

    print("\n" + "-" * 88)
    print(f"{'ID':<12}{'NAME':<24}{'AGE':<8}{'COURSE':<20}{'MARKS':<10}{'GRADE':<8}")
    print("-" * 88)
    for s in students:
        print(f"{s['student_id']:<12}{s['name']:<24}{s['age']:<8}"
              f"{s['course']:<20}{s['marks']:<10}{s['grade']:<8}")
    print("-" * 88)


def search_student():
    students = load_students()
    student_id = input("Enter student ID to search: ").strip()
    student = find_student(students, student_id)
    if student:
        print("\nStudent found:")
        for key, value in student.items():
            print(f"{key.replace('_', ' ').title()}: {value}")
    else:
        print("Student not found.")


def update_student():
    students = load_students()
    student_id = input("Enter student ID to update: ").strip()
    student = find_student(students, student_id)
    if not student:
        print("Student not found.")
        return

    print("Press Enter to keep the existing value.")
    name = input(f"Name [{student['name']}]: ").strip()
    age_text = input(f"Age [{student['age']}]: ").strip()
    course = input(f"Course [{student['course']}]: ").strip()
    marks_text = input(f"Marks [{student['marks']}]: ").strip()

    if name:
        student["name"] = name
    if age_text:
        try:
            age = int(age_text)
            if not 1 <= age <= 120:
                raise ValueError
            student["age"] = str(age)
        except ValueError:
            print("Invalid age; existing age retained.")
    if course:
        student["course"] = course
    if marks_text:
        try:
            marks = int(marks_text)
            if not 0 <= marks <= 100:
                raise ValueError
            student["marks"] = str(marks)
            student["grade"] = calculate_grade(marks)
        except ValueError:
            print("Invalid marks; existing marks and grade retained.")

    save_students(students)
    print("Student record updated.")


def delete_student():
    students = load_students()
    student_id = input("Enter student ID to delete: ").strip()
    student = find_student(students, student_id)
    if not student:
        print("Student not found.")
        return

    confirm = input(f"Delete {student['name']} (ID: {student_id})? (y/n): ").strip().lower()
    if confirm == "y":
        students.remove(student)
        save_students(students)
        print("Student deleted.")
    else:
        print("Deletion cancelled.")


def main():
    actions = {
        "1": add_student,
        "2": view_students,
        "3": search_student,
        "4": update_student,
        "5": delete_student,
    }
    while True:
        print("\n===== STUDENT MANAGEMENT SYSTEM =====")
        print("1. Add student")
        print("2. View students")
        print("3. Search student")
        print("4. Update student")
        print("5. Delete student")
        print("6. Exit")
        choice = input("Choose an option (1-6): ").strip()

        if choice in actions:
            try:
                actions[choice]()
            except (OSError, csv.Error) as error:
                print(f"File operation failed: {error}")
        elif choice == "6":
            print("Thank you for using the Student Management System.")
            break
        else:
            print("Invalid choice. Please select 1 to 6.")


if __name__ == "__main__":
    main()