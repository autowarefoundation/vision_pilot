#include <iostream>
#include <stdexcept>
#include <fstream>
#include <vehicle_interface/file_interface.hpp>

namespace vehicle_interface
{
    FileInterface::FileInterface(const std::string& filename, bool loop) : VehicleInterface(), loop_(loop)
    { // misra-21-6-1-startup-alloc
        std::ifstream file(filename); // misra-21-6-1-startup-alloc
        if (file.is_open()) // misra-0-0-2-runtime-io-state
        {
            std::string line; // misra-21-6-1-startup-alloc
            while (std::getline(file, line))
            {
                // skip empty lines
                if (line.find_first_not_of(" \t\r\n") == std::string::npos)
                {
                    continue;
                }
                try
                {
                    double value = std::stod(line);
                    speeds_.push_back(value);
                }
                catch (const std::exception& e)
                {
                    std::cerr << "Warning: skipping invalid line: \"" << line
                        << "\" (" << e.what() << ")" << std::endl;
                }
            }

            file.close();
        }
    }

    double FileInterface::read()
    {
        if (speeds_.empty())
        {
            throw std::runtime_error("FileInterface: no speeds loaded");
        }

        if (frame_cnt_ >= speeds_.size())
        {
            if (loop_)
            {
                frame_cnt_ = 0U;
            }
            else
            {
                throw std::runtime_error("FileInterface: read() called past end of speeds data");
            }
        }

        return speeds_[frame_cnt_++]; // misra-8-20-1-size-bounded-increment
    }

    void FileInterface::write(double /* steering */, double /* acceleration */)
    {
    }
} // namespace vehicle_interface
