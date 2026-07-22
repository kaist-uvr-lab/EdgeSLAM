#include <vis/VisObject.h>

namespace EdgeSLAM {
	namespace Visualization {
		void VisObject::SetData(cv::Mat& _data) {
			{
				std::unique_lock<std::mutex> lock(mMutex);
				data = _data.clone();
			}
			mbNeedVis = true;
		}
		void VisObject::GetData(cv::Mat& _data) {
			{
				std::unique_lock<std::mutex> lock(mMutex);
				_data = data.clone();
			}
		}
	}
}